"""Experiment A2: bidirectional cross-modal attention between face and voice embeddings.

FOP embeds each modality alone. CrossFOP lets the two embeddings of a pair inform
each other before fusion. `model.py` is not touched: CrossFOP subclasses FOP, keeps
its layer names, and adds one module, `cross`.

Inputs are single vectors, not sequences, and softmax over one key is always 1. So
each 128-d branch output is first expanded into T learned tokens of d dimensions,
and attention runs over those tokens. With f and v the branch outputs:

    Z_f = LN(reshape(W_f f))            Z_v = LN(reshape(W_v v))            [B, T, d]
    face  <- voice:  C_f = softmax(Q_f(Z_f) K_v(Z_v)^T / sqrt(d_h)) V_v(Z_v)
    voice <- face:   C_v = softmax(Q_v(Z_v) K_f(Z_f)^T / sqrt(d_h)) V_f(Z_f)
    f' = normalize(f + gamma_f * O_f(C_f))     v' = normalize(v + gamma_v * O_v(C_v))

The two directions have separate parameters and both read the same pre-update
tokens. gamma is a learnable per-channel gate. `f'` and `v'` then go through the
unchanged GatedFusion, so the scored embeddings are tanh(f') and tanh(v').

Everything in `cross` works on each row alone (LayerNorm, no BatchNorm, no dropout).
A row's output therefore never depends on other rows, and scoring extra negative
pairs through it cannot disturb BatchNorm statistics anywhere. See
versions/03_a2_cross_attention/README.md.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import FOP, init_weights

# Seeds the cross module's constructor, so building it does not consume the global random stream.
_CROSS_CONSTRUCTION_SEED = 20270101


class CrossAttention(nn.Module):
    """Multi-head attention from query tokens to key/value tokens of the other modality."""

    def __init__(self, token_dim: int, heads: int):
        super().__init__()
        if token_dim % heads != 0:
            raise ValueError("token_dim must be divisible by heads.")
        self.heads = heads
        self.head_dim = token_dim // heads
        self.query = nn.Linear(token_dim, token_dim)
        self.key = nn.Linear(token_dim, token_dim)
        self.value = nn.Linear(token_dim, token_dim)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = x.shape
        return x.view(batch, tokens, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, queries: torch.Tensor, context: torch.Tensor):
        """Return attended tokens [B, T, d] and the attention weights [B, heads, T, T]."""
        q, k, v = self._split(self.query(queries)), self._split(self.key(context)), self._split(self.value(context))
        weights = torch.softmax(q @ k.transpose(-1, -2) / self.head_dim ** 0.5, dim=-1)
        attended = (weights @ v).transpose(1, 2).reshape(queries.shape)
        return attended, weights


class CrossModalBlock(nn.Module):
    """Residual bidirectional cross-attention on a face and a voice embedding."""

    def __init__(self, embed_dim: int, tokens: int, token_dim: int, heads: int, gamma_init: float):
        super().__init__()
        self.tokens, self.token_dim = tokens, token_dim
        self.face_tokens = nn.Linear(embed_dim, tokens * token_dim)
        self.voice_tokens = nn.Linear(embed_dim, tokens * token_dim)
        self.face_norm = nn.LayerNorm(token_dim)
        self.voice_norm = nn.LayerNorm(token_dim)
        self.face_to_voice = CrossAttention(token_dim, heads)  # face queries, voice keys and values
        self.voice_to_face = CrossAttention(token_dim, heads)  # voice queries, face keys and values
        self.face_out = nn.Linear(tokens * token_dim, embed_dim)
        self.voice_out = nn.Linear(tokens * token_dim, embed_dim)
        self.face_gamma = nn.Parameter(torch.full((embed_dim,), float(gamma_init)))
        self.voice_gamma = nn.Parameter(torch.full((embed_dim,), float(gamma_init)))

    def forward(self, face: torch.Tensor, voice: torch.Tensor, return_attention: bool = False):
        """Return the updated (face, voice), each [B, embed_dim] with unit norm.

        `face` and `voice` must be row-aligned: row i is one face-voice pair.
        """
        if face.dim() != 2 or voice.dim() != 2 or face.shape != voice.shape:
            raise ValueError(f"face and voice must be [B, embed_dim] and equal, got {tuple(face.shape)} "
                             f"and {tuple(voice.shape)}.")
        batch = face.size(0)
        face_tokens = self.face_norm(self.face_tokens(face).view(batch, self.tokens, self.token_dim))
        voice_tokens = self.voice_norm(self.voice_tokens(voice).view(batch, self.tokens, self.token_dim))
        face_context, face_weights = self.face_to_voice(face_tokens, voice_tokens)
        voice_context, voice_weights = self.voice_to_face(voice_tokens, face_tokens)
        face_delta = self.face_out(face_context.reshape(batch, -1))
        voice_delta = self.voice_out(voice_context.reshape(batch, -1))
        new_face = F.normalize(face + self.face_gamma * face_delta)
        new_voice = F.normalize(voice + self.voice_gamma * voice_delta)
        if return_attention:
            return new_face, new_voice, {"face_to_voice": face_weights, "voice_to_face": voice_weights}
        return new_face, new_voice


class CrossFOP(FOP):
    """FOP with a cross-modal block between the branches and the fusion layer.

    The inherited layers are built first and in FOP's order. The cross module is then
    built and initialised under a private seed, so it never draws from the global
    random stream. For the same global seed the original branches, fusion and
    classifier therefore start from exactly FOP's weights, and branch dropout sees
    the same random stream as FOP's.
    """

    def __init__(self, face_dim: int, voice_dim: int, n_classes: int, dim_embed: int = 128,
                 mid_att_dim: int = 128, fusion: str = "gated", cross_tokens: int = 4,
                 cross_token_dim: int = 32, cross_heads: int = 4, cross_gamma_init: float = 0.1):
        if fusion != "gated":
            raise ValueError("CrossFOP needs gated fusion, whose outputs are tanh of its inputs.")
        super().__init__(face_dim, voice_dim, n_classes, dim_embed, mid_att_dim, fusion)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(_CROSS_CONSTRUCTION_SEED)
            self.cross = CrossModalBlock(dim_embed, cross_tokens, cross_token_dim, cross_heads, cross_gamma_init)
            self.cross.apply(init_weights)

    def encode(self, face: torch.Tensor, voice: torch.Tensor):
        """The independent branches: [B, face_dim] and [B, voice_dim] to two [B, dim_embed]."""
        return self.face_branch(face), self.voice_branch(voice)

    def interact(self, face_branch: torch.Tensor, voice_branch: torch.Tensor):
        """Cross-attention then fusion. Returns (fused, face_out, voice_out) for matched rows."""
        face, voice = self.cross(face_branch, voice_branch)
        return self.fusion_layer(face, voice)

    def pair_embeddings(self, face_branch: torch.Tensor, voice_branch: torch.Tensor):
        """The scored embeddings of arbitrary row-aligned pairs, without fusion or BatchNorm.

        Equal to interact()'s face_out and voice_out. Used to score negative pairs, which
        must not pass through the fusion layer's BatchNorm.
        """
        face, voice = self.cross(face_branch, voice_branch)
        return torch.tanh(face), torch.tanh(voice)

    def forward(self, face: torch.Tensor, voice: torch.Tensor):
        """Return (fused features, logits, face embedding, voice embedding), as FOP does."""
        fused, face_out, voice_out = self.interact(*self.encode(face, voice))
        return fused, self.logits_layer(fused), face_out, voice_out

"""The two English FLAG 2027 evaluation conditions (handoff copy: English only).

Source: evaluation plan, "Evaluation Metric" and "Submission Format".
"Standard" is the `no_gender` track. English is the language the system is trained on.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Condition:
    key: str
    display_name: str
    track: str
    language: str
    heard_suffix: str

    @property
    def submission_path(self) -> str:
        """Path inside the submission ZIP, as listed in the evaluation plan."""
        return f"{self.track}/sub_score_v4_{self.language}_{self.heard_suffix}.txt"


CONDITIONS: tuple[Condition, ...] = (
    Condition("standard_english", "Standard English", "no_gender", "English", "heard"),
    Condition("gender_english", "Gender-constrained English", "gender", "English", "heard"),
)

FACE_DIM = 4096
VOICE_DIM = 192
NUM_TRAIN_IDENTITIES = 70

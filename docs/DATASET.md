# Dataset access and terms

The project uses the English part of the FLAG 2027 training data. **Nothing from it is included here.** The
[official page](https://mavceleb.github.io/dataset/competition.html) limits use to research within the challenge and forbids
sharing, publishing or re-hosting the raw data **or the pre-extracted features**. Get it from that page.

```
<DATA_ROOT>/
  meta_file_train_set.csv                              speaker ID and gender
  train_set/train_set/train_English.txt                6,485 rows
  train_set/features/faces/train_English_faces.csv     6,485 x 4,097 (features + class label)
  train_set/features/voices/train_English_voices.csv   6,485 x 193   (features + class label)
```

Set the location with `--data-root` or the `FLAG2027_DATA_ROOT` environment variable.

| Fact | Value |
| --- | ---: |
| Face-voice rows | 6,485 |
| Identities | 70 (30 F, 40 M) |
| Unique face files / voice files | 6,041 / 4,029 |
| Samples per identity | 2 to 226, median 92 |
| Rows reusing a voice file / face file | 2,456 / 444 |

Run logs and configs here contain only settings and aggregate metrics.

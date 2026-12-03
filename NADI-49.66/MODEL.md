# How the NADI-49.66 model works

This model identifies the spoken Arabic dialect of an audio recording. Given a clip, it gives a score to each of 20 labels (19 country dialects plus Modern Standard Arabic) and predicts the label with the highest score.

It scored **49.66% top-1 accuracy (436 of 878 clips)** on the NADI 2026 Task 2 blind test set, in CodaBench submission 1078006 (post-evaluation phase).

## Labels

The class order below is used everywhere: in score matrices, in the submission ZIP, and in the country offsets. Indices start at 0.

```text
 0 MSA   1 BAH   2 TUN   3 ALG   4 EGY   5 IRA   6 JOR   7 KSA   8 KUW   9 LEB
10 LIB  11 MAU  12 MOR  13 OMA  14 PAL  15 QAT  16 SUD  17 SYR  18 UAE  19 YEM
```

## Overview

The model doesn't rely on one network. It combines two kinds of evidence:

- **Acoustic:** how the speech sounds, read directly from the audio.
- **Lexical:** which words are used, read from transcripts produced by speech recognition models.

Four families of classifiers each produce 20 scores per clip. A final fusion step merges them into one prediction.

| Family | Share | What it is |
|---|---|---|
| `incumbent` | 60% | The earlier speech-and-transcript ensemble: acoustic classifier, Whisper-transcript classifier, fine-tuned Cohere encoder, Jais-ASR direct decision and a lexical stage |
| `external` | 20% | Word- and character-level classifier on the transcripts |
| `lexical` | 10% | Multi-query MARBERTv2 classifier on the paired transcripts, with acoustic features |
| `jais32` | 10% | Jais 3 32B classifier on the transcripts |

## Pipeline

`predict.py` runs 13 stages in order on one GPU, using four separate Python environments.

| # | Environment | Stage | Output |
|---|---|---|---|
| 1 | speech | AraBEST acoustic features and fine-tuned acoustic classifier | acoustic scores, layer-20 features |
| 2 | text | Whisper large-v3 transcription | `whisper.jsonl` |
| 3 | cohere | Cohere Arabic transcription | `cohere.jsonl` |
| 4 | text | Pair the two transcripts per clip | `paired.jsonl` |
| 5 | text | Combine acoustic and Whisper-text evidence | `baseline.npz` |
| 6 | jais | Jais-ASR direct dialect decision | `jais-direct.npz` |
| 7 | cohere | Fine-tuned Cohere upper encoder | `cohere-upper.npz` |
| 8 | text | Lexical stage E on both transcripts | `stage-e.npz` |
| 9 | text | Mix stages 5–8 into the incumbent family | `incumbent.npz` |
| 10 | text | External word/character classifier | `external.npz` |
| 11 | text | MARBERTv2 lexical branch | `lexical.npz` |
| 12 | jais | Jais 3 32B branch | `jais32.npz` |
| 13 | text | Final fusion | `submission.zip` |

Then `predict.py` writes `predictions.tsv` with one `id`/`dialect` row per clip, in input order.

## Final fusion (`fuse_scores.py`)

For each clip, the fusion step:

1. divides each family's 20 logits by that family's temperature;
2. converts them to log-probabilities with a log-softmax;
3. averages the log-probabilities using the 60/20/10/10 weights. A family that has no usable evidence for a clip is skipped, and the remaining weights are renormalized;
4. adds one fixed offset per country;
5. predicts the class with the highest result.

Averaging log-probabilities is the same as taking a weighted geometric mean of the probabilities, which is why the recipe is in `"geometric"` mode. The temperatures, weights and the 20 offsets are stored in `example/recipe.json`. The script refuses any recipe file whose SHA-256 doesn't match the scored one, so the submitted model can't change by accident.

## Upstream models

The pipeline builds on eight public checkpoints, pinned to exact revisions in `upstream.json` (106 files, 91.3 GB). `bootstrap.py` downloads them and checks every file's size and digest.

| Model | Role |
|---|---|
| Elyadata/AraBEST-RQ-300M-6k | Arabic speech encoder for acoustic features |
| openai/whisper-large-v3 | Transcription |
| CohereLabs/cohere-transcribe-arabic-07-2026 | Transcription and fine-tuned encoder (gated: request access) |
| IFM/Jais-ASR | Direct dialect decision |
| VARabi/NADI2024-baseline | Text dialect model |
| CAMeL-Lab/bert-base-arabic-camelbert-mix-did-madar-corpus26 | Text dialect model (MADAR-26) |
| UBC-NLP/MARBERTv2 | Lexical branch |
| inception42/Jais-3-32B | Transcript classifier (needs ~80 GB GPU) |

## Fitted weights

The weights our team trained are distributed as three ZIP archives (parts 02–04), not in Git. `weights.json` lists all 13 files with their SHA-256, and `verify_weights.py` checks them.

- **Part 02, AraBEST:** fine-tuned acoustic model (`full-arabest.pt`, 787 tensors, optimizer state removed), three layer-20 heads (seeds 490–492) and normalization statistics.
- **Part 03, Cohere:** fine-tuned Cohere encoder (step 1200).
- **Part 04, Text:** stage-E lexical model, external classifier, Jais 32B linear and nonlinear heads, MARBERTv2 branch and fusion heads, and the Whisper TF-IDF classifier.

## Reproducing the result

You only need NumPy and part 01. This replays the official submission from the four saved family scores:

```sh
python fuse_scores.py --selection example/recipe.json --ids example/blind-ids.txt \
  --incumbent example/incumbent.npz --lexical example/lexical.npz \
  --external example/external.npz --jais32 example/jais32.npz \
  --verify-official example/official-submission.zip --output replay.zip
```

It reproduces all 878 predictions, with a maximum score difference of 8.89 × 10⁻¹⁶.

## Running on new audio

1. Set up the four environments (`ENVIRONMENTS.md`).
2. Restore the upstream snapshots: `python bootstrap.py` (`UPSTREAM.md`).
3. Extract parts 02–04 and run `python verify_weights.py`.
4. Write a `clips.jsonl` manifest with one `{"id": ..., "path": ...}` per line.
5. Run `CUDA_VISIBLE_DEVICES=0 python predict.py --audio clips.jsonl --output results`. Add `--dry-run` first to check the inputs and print all 13 commands.

Requirements: Linux x86-64, Python 3.12, one NVIDIA GPU (an 80 GB A100 for Jais 3 32B).

## Files in this commit

`README.md`, `MODEL.md`, `FUSION.md`, `ENVIRONMENTS.md`, `UPSTREAM.md`, `predict.py`, `fuse_scores.py`, `bootstrap.py`, `verify_weights.py`, `upstream.json`, `weights.json`, `code-checksums.json`. The 10 files listed in `code-checksums.json` match their recorded SHA-256. The `predecessor/`, `branches/`, `example/`, `handoff/`, `environments/` and `training/` folders are not in this commit yet, so the pipeline and the replay need them added before they can run.

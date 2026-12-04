# NADI spoken Arabic dialect model

This is the ensemble that scored **49.66% (436/878)** in NADI 2026 Task 2 post-evaluation, submission 1078006. It takes an audio recording and produces scores for 20 Arabic dialect labels, including Modern Standard Arabic. [CodaBench submission](https://www.codabench.org/competitions/17168/detailed_results/1078006/)

The post-evaluation ensemble is a separate benchmark entry from the course’s matched E11 research comparisons. This directory contains the public overview, entry-point scripts, and checkpoint catalog. The four-part team handoff supplies the example inputs, supporting code, and fitted weights.

## Unpack the team handoff

Extract all four ZIP files into the same parent directory. They populate one folder named `NADI-49.66`. Part 01 contains inference code, calibration, setup instructions, and the scored benchmark example. Part 02 contains the trained AraBEST acoustic classifier, three additional heads, and normalization statistics. Part 03 contains the trained portion of the Cohere acoustic classifier. Part 04 contains the trained lexical and Jais classifier weights. The included AraBEST state has every fitted model tensor. Removing optimizer state reduces the transfer size. Run `python3 verify_weights.py` inside the model folder to check all 13 fitted files against the release hashes.

## Reproduce the official submission

From inside `NADI-49.66`, use a Python 3.12 environment with NumPy. This check uses the four saved component outputs on all 878 official clips and needs only part 01. The replay matched all 878 archived predictions.

```sh
python fuse_scores.py --selection example/recipe.json --ids example/blind-ids.txt \
  --incumbent example/incumbent.npz --lexical example/lexical.npz \
  --external example/external.npz --jais32 example/jais32.npz \
  --verify-official example/official-submission.zip --output replay.zip
```

## Classify new recordings

Use Linux with an NVIDIA CUDA GPU. The Jais 3 32B feature extractor uses a large GPU. The handoff includes the fitted weights. Restore the eight pinned foundation model snapshots into the same folder using `bootstrap.py` and your own Hugging Face access. The snapshots total 91.3 GB. Set up the Python environments from the included instructions, then run `predict.py --help` for the audio manifest and runtime arguments. [Runtime setup](ENVIRONMENTS.md) · [Upstream checkpoints, access and credits](UPSTREAM.md)

The audio manifest is UTF-8 JSON Lines. Each line supplies a unique recording ID and an audio file path relative to the manifest or an absolute path.

```json
{"id":"clip-001","path":"audio/clip-001.wav"}
```

The final mixture combines a speech-and-transcript ensemble at 60%, an external word and character classifier at 20%, a MARBERTv2 classifier at 10%, and a Jais 3 32B classifier at 10%. It applies the saved temperatures and country offsets. The benchmark receipt uses top-1 accuracy over one prediction per clip. [Fusion and class order](FUSION.md). The unpacked handoff documents the acoustic, speech-and-transcript, and additional model stages.

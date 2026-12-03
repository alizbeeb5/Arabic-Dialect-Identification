# Run the 49.66% ensemble on new recordings

The complete ensemble runs its stages sequentially on one CUDA GPU. The cluster used Linux x86-64, Python 3.12.16 and NVIDIA A100 GPUs. An 80 GB A100 can hold the Jais 3 32B BF16 model. Allow local storage for the eight upstream snapshots and the project’s fitted parameters. The orchestration script itself uses Python’s standard library. [Upstream models and download instructions](UPSTREAM.md)

## Four Python environments

| Environment | Reference versions | Work |
|---|---|---|
| `speech` | PyTorch and torchaudio 2.7.1 with CUDA 12.6, SpeechBrain 1.1.2, NumPy 2.5.5 | Original AraBEST full-duration features and the fine-tuned acoustic classifier |
| `text` | PyTorch 2.14.1 with CUDA 13.0, Transformers 4.56.2, scikit-learn 1.9.1, NumPy 2.5.4 | Whisper, NADI24, MADAR26, the trained text classifiers and score fusion |
| `cohere` | PyTorch 2.14.1 with CUDA 13.0, Transformers 5.16.1, NumPy 2.5.5 | Cohere Arabic transcription and its separately fine-tuned upper encoder |
| `jais` | PyTorch 2.14.1 with CUDA 13.0, Transformers 5.16.1, NumPy 2.5.4 | Jais-ASR direct dialect decision and Jais 3 32B transcript classification |

The version pins in `environments/` use metadata from the reference runtime and its captured package lists. The cluster ran a common base with separate Python package overlays for text, Cohere and Jais. The commands below install isolated environments with the corresponding inference dependencies. The original runs establish the underlying package versions. Installation from wheel repositories on a new machine requires those wheels and a compatible NVIDIA driver. [PyTorch wheel installation](https://pytorch.org/get-started/locally/)

From the unpacked package directory, use Python 3.12 to create four environments. Select the CUDA wheel index for each runtime and install its remaining packages from the text file. These commands install packages only. Download model files separately with `bootstrap.py`.

```bash
set -e
for runtime in speech text cohere jais; do
    python3.12 -m venv ".venvs/$runtime"
done
.venvs/speech/bin/python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1 torchaudio==2.7.1
for runtime in text cohere jais; do
    ".venvs/$runtime/bin/python" -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1
done
for runtime in speech text cohere jais; do
    ".venvs/$runtime/bin/python" -m pip install --only-binary=:all: -r "environments/$runtime.txt"
    ".venvs/$runtime/bin/python" -m pip check
done
```

## Predict

Place one record per line in `clips.jsonl`. Each `id` is a unique, nonempty string. Recording paths can be absolute or relative to the manifest. SoundFile must be able to decode each input.

```json
{"id":"clip-001","path":"audio/clip-001.wav"}
{"id":"clip-002","path":"audio/clip-002.flac"}
```

After extracting the fitted model files into the package and restoring upstream snapshots, choose one GPU and run from the package directory.

```bash
CUDA_VISIBLE_DEVICES=0 python3 predict.py --audio clips.jsonl --output results
```

The default model root is the directory containing `predict.py`. Use `--project` if the original model directory structure is elsewhere. If you already have equivalent environments, pass `--speech-python`, `--text-python`, `--cohere-python` and `--jais-python` with their executable paths. The wrapper clears any inherited `PYTHONPATH` before starting the four environments and enables offline model loading. A cluster that uses package overlays can give each runtime its own executable wrapper that sets its environment before invoking Python.

`--dry-run` checks input IDs and file paths and prints all 13 commands without loading weights or writing results. The output directory must be new or empty. A successful run writes `results/predictions.tsv` with one ID and dialect per row in input order, `results/submission.zip` with scores and zero-based class indices, and the transcripts and component scores used for each prediction. The final directory becomes visible after all stages succeed.

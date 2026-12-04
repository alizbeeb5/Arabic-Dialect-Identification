# Upstream models

The ensemble uses 106 upstream files totaling 91,256,954,823 bytes (85.0 GiB). The setup tool downloads each pinned snapshot directly from its publisher and verifies every selected file. The shared archive contains the project’s fitted parameters and a replay example. The upstream files are downloaded separately.

Install Hugging Face Hub in the Python environment used to download the snapshots. Sign in to your own Hugging Face account and obtain access to the Cohere model before running the download. [Hub download guide](https://huggingface.co/docs/huggingface_hub/guides/download) · [Cohere access](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026)

```bash
python -m pip install huggingface_hub
hf auth login
python bootstrap.py --project /path/to/NADI-2026-Task-2 --list
python bootstrap.py --project /path/to/NADI-2026-Task-2
python bootstrap.py --project /path/to/NADI-2026-Task-2 --verify-only
```

To stage one repository, append `--repo` and its identifier from the table. Running the download again checks completed files and fetches missing files. Use a fresh destination if an existing file differs. All class scores and fitted parameters stay on your machine when restoring upstream models.

## Attribution

The recorded revisions and model cards identify the upstream authors and their published terms. Five snapshots declare Apache License 2.0 in their model metadata. The pinned metadata for the other three leaves the license field unset. Each download retains the publisher’s model card. [Apache License 2.0](notices/Apache-2.0.txt)

| Publisher model | Pinned tree | Model-card license | Project directory |
| --- | --- | --- | --- |
| [Elyadata/AraBEST-RQ-300M-6k](https://huggingface.co/Elyadata/AraBEST-RQ-300M-6k/blob/dff453e2b5f72f76211a523b1050691967e5a59b/README.md) | [`dff453e2b5f7`](https://huggingface.co/Elyadata/AraBEST-RQ-300M-6k/tree/dff453e2b5f72f76211a523b1050691967e5a59b) | Unspecified | `handoff/arabest` |
| [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3/blob/06f233fe06e710322aca913c1bc4249a0d71fce1/README.md) | [`06f233fe06e7`](https://huggingface.co/openai/whisper-large-v3/tree/06f233fe06e710322aca913c1bc4249a0d71fce1) | Apache-2.0 | `training/text/weights/whisper` |
| [VARabi/NADI2024-baseline](https://huggingface.co/VARabi/NADI2024-baseline/blob/65b3d251e04ef6ee34a528f1de572c6f57f73ab5/README.md) | [`65b3d251e04e`](https://huggingface.co/VARabi/NADI2024-baseline/tree/65b3d251e04ef6ee34a528f1de572c6f57f73ab5) | Unspecified | `training/out-of-domain/lexical/assets/nadi24` |
| [CAMeL-Lab/bert-base-arabic-camelbert-mix-did-madar-corpus26](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-mix-did-madar-corpus26/blob/0a6f7d73d22bfe014a029d4a29f60c3c31d85ad2/README.md) | [`0a6f7d73d22b`](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-mix-did-madar-corpus26/tree/0a6f7d73d22bfe014a029d4a29f60c3c31d85ad2) | Apache-2.0 | `training/out-of-domain/lexical/assets/madar26` |
| [IFM/Jais-ASR](https://huggingface.co/IFM/Jais-ASR/blob/1323995fa189c479369a3929be0e95039eba5cba/README.md) | [`1323995fa189`](https://huggingface.co/IFM/Jais-ASR/tree/1323995fa189c479369a3929be0e95039eba5cba) | Apache-2.0 | `handoff/jais-asr` |
| [CohereLabs/cohere-transcribe-arabic-07-2026](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026/blob/c3e911b42149bf7a1e53d5cef9878aee87515a23/README.md) | [`c3e911b42149`](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026/tree/c3e911b42149bf7a1e53d5cef9878aee87515a23) | Apache-2.0 | `training/benchmark-optimization/cohere/weights` |
| [UBC-NLP/MARBERTv2](https://huggingface.co/UBC-NLP/MARBERTv2/blob/fe88db9db8ccdb0c4e1627495f405c44a5f89066/README.md) | [`fe88db9db8cc`](https://huggingface.co/UBC-NLP/MARBERTv2/tree/fe88db9db8ccdb0c4e1627495f405c44a5f89066) | Unspecified | `training/text/weights/marbert` |
| [inception42/Jais-3-32B](https://huggingface.co/inception42/Jais-3-32B/blob/c87efc1f6d94b1f5152ba1d2220aa68cdcb5f4ed/README.md) | [`c87efc1f6d94`](https://huggingface.co/inception42/Jais-3-32B/tree/c87efc1f6d94b1f5152ba1d2220aa68cdcb5f4ed) | Apache-2.0 | `training/benchmark-scale/jais32/weights` |

The upstream manifest records file sizes and content digests. Large File Storage objects use SHA-256. Git blobs use SHA-1 over the Git blob header and contents. [Machine-readable manifest](upstream.json)

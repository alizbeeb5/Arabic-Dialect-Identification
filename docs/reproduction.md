# Reproducing the experiments

Start from the repository root. The evidence replay takes seconds on a CPU and works with Python 3.10 or later.

```bash
python scripts/replay_e11.py
```

The expected original Casablanca gains are +10.07, +4.60, and +1.17 macro-F1 pp at 1K, 4K, and 16K labels. They are recomputed from archived seed scores. The replay also recomputes accuracy, macro-F1 and coverage for 45 fresh-replication matrices and 60 factorial matrices, then checks the paired seed contrasts and their means against the archive. It should report +3.43 pp for fresh VIB and +3.10 pp for the fresh deterministic mean penalty. The internal tolerance is `1e-8` in the units of the compared CSV fields, allowing decimal rounding. Recreating bootstrap intervals requires per-clip predictions.

## Fit the original E11 protocol on Kaggle or Colab

| Runtime | Notebook | Persistent inputs and outputs |
| --- | --- | --- |
| Kaggle | [AraBEST experiments for Kaggle](../notebooks/research/ADI20_AraBEST_All_Experiments_Kaggle.ipynb) | Add existing cache parts as input if available. Download the milestone ZIPs from the run output to resume in another session. |
| Colab | [AraBEST experiments for Colab](../notebooks/research/ADI20_AraBEST_All_Experiments_Colab.ipynb) | Mount Drive. The settings cell gives the cache path, optional input folder, and run output folder under the project directory. |

1. Enable a GPU and network access. Kaggle can use separate GPUs for head fitting and encoding. Either notebook can run on one GPU. Use your own Hugging Face account and runtime secret `HF_TOKEN` if dataset access requires one.
2. Keep `RUN = (11,)` for the primary comparison. Set `PREFLIGHT_ONLY = True` and run the notebook to check the pinned manifests, planned cohorts, and cache coverage. The notebook can read the checksum-verified manifests from its pinned GitHub checkout. It also accepts the historical full-manifest bundle.
3. Restore `PREFLIGHT_ONLY = False`. With `E11_ENCODE_MISSING = True`, extraction fills missing feature rows from the pinned dataset revisions. A matching cache speeds up reruns, and the cache records provenance and per-clip audio identity.
4. Save each completed E11 stage archive and the run record. The exports include the 4K sweep, source-dev selection, checkpoint provenance, seed-level metrics, paired comparisons, corpus separation, and per-dialect scores. Reattach compatible fitted-head archives and cache parts when resuming.
5. Use `RUN = (2, 4, 11)` for the original E11 and layer/corpus probe protocols. Select additional experiment IDs from the launch guide. Some supporting runs consume more storage or use previously fitted heads. The notebook settings document their prerequisites.

## Refit the 1K Layer 20 runs

Use the [Layer 20 controls notebook](../notebooks/research/ADI20_E11_Layer20_KL_Controls_Kaggle.ipynb) with Python 3.12, Jupyter, Git, and a CUDA-compatible PyTorch and torchaudio pair. Install the [acoustic dependencies](../environments/acoustic.txt) appropriate to the runtime plus `pandas`, `scikit-learn`, and `nbconvert`. Attach the private [pooled feature cache](https://www.kaggle.com/datasets/alizbeeb/adi20-arabest-cache-private) if you have access. With your authorized Hugging Face access, the notebook can instead extract missing features from the pinned audio and AraBEST revisions. Set `HF_TOKEN` through your runtime credentials if required.

From the repository root, set the following variables in the notebook kernel environment or run this preflight from a terminal. Use a new output directory as shown so the checked-in records remain clear.

```bash
E11_REPLICATION=1 E11_BUDGETS=1000 E11_PREFLIGHT_ONLY=1 \
E11_SKIP_CORPUS_PROBE=1 E11_CACHE_INPUT="$PWD/inputs" \
E11_OUTPUT_ROOT="$PWD/runs/e11-review" E11_RUNNER_COMMIT="$(git rev-parse HEAD)" \
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
  --output /tmp/e11-review-preflight.ipynb \
  notebooks/research/ADI20_E11_Layer20_KL_Controls_Kaggle.ipynb
```

1. Inspect the generated `cache_coverage.csv`. Use `E11_CACHE_INPUT` to point at the mounted cache directory. If `to_encode` is nonzero, set `E11_ENCODE_MISSING=1` for the fit or attach compatible cache parts. A known Casablanca decode failure is excluded from feature extraction and stays in the metric denominator.
2. Remove `E11_PREFLIGHT_ONLY=1` to fit and score the stochastic baseline, full VIB, mean-only, and source-tuned AdamW arms. The notebook saves checkpoints, standardizers, per-clip predictions and matrices. Follow the [replication protocol](../experiments/specs/E11-replication.md#execution-and-outputs) for the optional EXP-04 probe.
3. Use `E11_MEAN_NOISE=1` in place of `E11_REPLICATION=1` for the factorial. Point `E11_REFERENCE_RUN` to the completed replication run folder for cross-run comparisons, and reuse the same pooled cache through `E11_CACHE_ROOT`. See the [factorial protocol](../experiments/specs/E11-mean-noise.md#run-and-outputs).
4. Compare run settings and cohort hashes against the [archived replication](../results/E11-replication/) and [factorial](../results/E11-mean-noise/) protocols. The archive identifies the fresh runner as `2528ee8+madry-patch`. A new fit from the reviewed notebook is a protocol-level reproduction. The exact cluster patch and fitted heads are outside the public checkout.

### Checkpoint and data provenance

- [AraBEST-RQ-300M-6k](https://huggingface.co/Elyadata/AraBEST-RQ-300M-6k/tree/dff453e2b5f72f76211a523b1050691967e5a59b). The notebook verifies the matching model and normalizer hashes.
- [ADI-20 Micro train and dev](https://huggingface.co/datasets/UBC-NLP/NADI_2026_ADI20_micro/tree/c8da454c9f474bb075d3fe608940ee29e8ccfa43) and [Casablanca validation](https://huggingface.co/datasets/UBC-NLP/Casablanca/tree/8951b1b88e28c1107142ced57967b8d16350951d). The runners pin releases and verify their manifests. Obtain the audio from the source datasets under their terms.

## Historical cohort assignments

The public notebooks generate balanced, nested training anchors and a balanced Casablanca diagnostic cohort from the pinned manifests. The original experiments used frozen historical membership. The public default therefore reproduces the experimental protocol with fresh training membership and fresh balanced Casablanca membership. It keeps the fixed ADI-20 development pilot and the full 6,819-row Casablanca E11 cohort.

For an exact replay, set `COHORT_ASSIGNMENTS_FILE` to a local JSON containing:

- `train` with keys `"2000"`, `"4000"`, `"8000"`, and `"16000"`. The value at each key is the list of zero-based row positions in the pinned ADI-20 training manifest for that size.
- `casablanca_balanced` with the 800 zero-based row positions in the pinned Casablanca validation manifest.

The notebook checks membership counts, class balance, nesting, and known split overlap. Keep the assignments local. For the EXP-03 perturbation study, supply the matching local assignments when reusing historical heads. Without those heads, the notebook refits the 8K head on the selected cohort.

## Source and evaluation checks

The notebooks pin the historical source revision `b64437a37e7eda2f1721a56860278640bf085bdd` to preserve the encoder and classifier implementation used in completed scaling runs. The [dataset protocol](protocol.md) documents the earlier pilot design. The [Casablanca audit](../reports/casablanca_validation_audit.md) records the frozen external-development manifest and its known limitations.

Run the shared evaluator tests and regenerate the original pilot comparison from repository evidence:

```bash
python -m unittest discover -s tests -p 'test_evaluate.py' -v
python src/analysis/week1_results.py --output-dir /tmp/adi20-week1-replay
```

The [acoustic environment](../environments/acoustic.txt), [text environment](../environments/text-pilot.txt), and [Jais environment](../environments/jais.txt) document the original workflows. Older [pilot notebooks](../notebooks/pilots/) reproduce earlier run designs and can require the original input manifests, transcripts, caches, or checkpoints named in their setup cells. The original E11 protocol rerun and the offline evidence replay have separate input requirements described above.

Build the working paper with `latexmk -pdf -cd paper/main.tex`.

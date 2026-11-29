# E11-FT: Does the E11 KL gain survive encoder fine-tuning?

MadryLab batch 1 · Draft spec · 2026-11-29

## 1. ID and owner

| | |
| --- | --- |
| ID | `E11-FT` |
| Owner | Fatima Karnib |
| Review and cluster run | Mohammad |
| Branch and results | `experiments/madry-batch-1` (draft PR #26), results in `results/E11-FT/` |
| Companion specs | [E11-replication](E11-replication.md) supplies the training draws, input layer, head and bootstrap. Pooling is tested in [EXP07-pooling](EXP07-pooling.md) |

## 2. Question and hypothesis

**Question.** At 1K labels, does the KL bottleneck still raise Casablanca validation macro-F1 when AraBEST is fine-tuned instead of frozen?

**Background.** With a frozen encoder, the KL head (128 dimensions, β = 0.01) beat the matched stochastic β = 0 head on full Casablanca validation at 1K labels, over seeds 490–492:

| AraBEST input | Casablanca macro-F1, β = 0 | Casablanca macro-F1, β = 0.01 | Paired gain, mean ± SD |
| --- | ---: | ---: | ---: |
| Layers 6–18 average (E11) | 0.4338 | 0.5344 | +10.07 ± 2.81 pp |
| Layer 20 | 0.5127 | 0.5744 | +6.17 ± 2.34 pp |

EXP-02 selected Layer 20 on ADI-20 dev. It scores higher than the layer average at both β values, and every other batch-1 spec uses it, so this spec does too. Fine-tuning is the obvious stronger baseline. It could make the regularizer unnecessary. It could also make it more useful, because about 250M trainable parameters can overfit 1,000 clips.

**Hypothesis.** The KL gain stays positive under fine-tuning but is smaller than with the frozen encoder.

**Null.** Fine-tuning removes the gain: it is zero, negative, or below the 2 pp that would make it worth keeping (§6).

## 3. Arms and matched controls

| Arm | Encoder | β | Role |
| --- | --- | --- | --- |
| `FRZ-0` | Frozen | 0 | Control for `FRZ-KL` |
| `FRZ-KL` | Frozen | 0.01 | Frozen KL setting, run in the shared training loop |
| `FT-0` | Fine-tuned | 0 | Control for `FT-KL` |
| `FT-KL` | Fine-tuned | 0.01 | Treatment |
| `REF-L20` | Frozen | 0 and 0.01 | Reference only: E11-replication's head loop (batch 256), refit by this runner on the same draws and features (arms `REF-L20-0` and `REF-L20-KL`) |

Each comparison changes one thing:

- **Primary:** KL gain with fine-tuning, Δ_FT = `FT-KL` − `FT-0`.
- **Gate:** KL gain with the frozen encoder, Δ_FRZ = `FRZ-KL` − `FRZ-0`.
- **Secondary:** interaction Δ_FT − Δ_FRZ (does the gain shrink?), and the effect of fine-tuning at each β (`FT-0` − `FRZ-0`, `FT-KL` − `FRZ-KL`).

`FRZ-0` and `FRZ-KL` differ from `REF-L20` only in the training loop: batch 32 with precomputed CPU noise, matching the fine-tuned arms, against batch 256 with an on-device noise generator in E11-replication. `REF-L20` links this spec's frozen arms to Ali's replication numbers. When his predictions are supplied, `analyze` also reports how closely the two agree.

**Changes from PR #18 arm C, and why.** Arm C (head `a5cfbf3`, closed PR) fine-tunes AraBEST with attention pooling over final-layer frames and an 848 → 256 → 20 MLP. This spec swaps those for the Layer 20 mean pooling and head that E11-replication uses, because:

- the request is to keep the E11 bottleneck head, so the KL gain means the same thing as in the frozen runs;
- frozen final-layer heads scored far lower on Casablanca than middle-layer heads in the team's pilot Casablanca check;
- attention pooling overfit in our 500-clip pilot (dev accuracy about 71% versus 83% for mean pooling), and pooling is EXP07-pooling's question.

Kept from arm C: AdamW, head LR 0.001, encoder LR grid starting at arm C's 1e-5, encoder weight decay 0.01 on weight matrices and 0 on bias and norm, gradient clip 1.0, effective batch 32 built from one-clip microbatches, FP32, full clips, no scheduler, augmentation or class rebalancing, last checkpoint, the training-only overfit gate (run once in the smoke stage), the longest-clip preflight and resumable checkpoints.

## 4. What stays fixed

The same in all four arms:

- **Encoder.** `Elyadata/AraBEST-RQ-300M-6k` at revision `dff453e2b5f72f76211a523b1050691967e5a59b` (`model.ckpt` sha256 `2e9dc634…`, `normalizer.ckpt` `30209fa8…`). Input is 16 kHz mono, resampled with `sinc_interp_hann`, full clips, FP32. The fbank and sentence normalizer always stay frozen.
- **Features.** Masked mean over valid frames of Conformer Layer 20's output (848 dimensions), then per-coordinate standardization. The statistics are computed once from the *pretrained* encoder on that seed's 1K draw, use the config's `std_floor`, and are then fixed buffers that are never refit. In the frozen arms this is exactly E11-replication's input. Layers 21–24 are not run, since the output does not depend on them.
- **Head.** E11's `VariationalDialectHead`: 848 → 256 → GELU → 128-dim mean and log-variance (clamped to [−12, 8]), then a linear 128 → 20 classifier. Training samples z. The noise comes from a CPU generator seeded with seed + 111 and is drawn in advance, so the frozen and fine-tuned arms get identical noise and a resumed run continues the same stream. Evaluation uses the posterior mean. Loss is cross-entropy + β × mean KL to N(0, I). The β = 0 control keeps the stochastic latent.
- **β = 0.01 and 128 dimensions,** carried over from E11 and the Layer 20 pilot unchanged. They are not re-tuned: this experiment tests the existing configuration.
- **Optimization.** AdamW (0.9, 0.999, eps 1e-8), head LR 0.001, head weight decay 0.01 on all head parameters (as in E11 and E11-replication), gradient clip 1.0, effective batch 32, **1,000 updates** (as in E11), which is 32 passes over 1,000 clips (arm C used 30 epochs). No scheduler. Final checkpoint.
- **Encoder LR** (fine-tuned arms only). One value, selected on full ADI-20 dev (§6) and shared by `FT-0` and `FT-KL`.
- **Pairing.** For a given seed, all four arms see the same 1K clips in the same order and start from the same head initialization (`torch.manual_seed(seed)` before building the head, as in E11-replication).
- **Frozen arms** run the encoder in eval mode. They read Layer 20 features that the runner extracts once, one clip per forward, through the same code path the fine-tuned arms use. Preflight checks that cached and live features agree on 50 clips (max absolute difference ≤ 1e-4).
- **Fine-tuned arms** use arm C's train-mode handling: encoder dropout on, fbank and normalizer in eval mode.

## 5. Training data and evaluation sets

**Training.** ADI-20 train, ADI-20 Micro revision `c8da454c9f474bb075d3fe608940ee29e8ccfa43` (manifest sha256 `56a75aa9…`). Each seed uses **the same 1K draw as E11-replication**: `random.Random(seed).sample(...)` takes 200 usable clips per dialect, the first 50 per dialect form the 1K draw, and the draw is shuffled. The runner regenerates the draws with this rule, and a unit test checks it against the notebook's code. When E11-replication's `ordered_training_draws.json` is supplied, the runner also checks every draw clip for clip. Seeds outside 493–497 use the same rule. The 11 draws are committed under `results/E11-FT/manifests/` with their digests in `draws.json`. Each has 1,000 clips and 2.38–2.55 h of audio, longest clip 30.0 s. The runner checks each draw's digest before fitting. No Casablanca audio is used for training, normalization statistics or selection.

**Selection.** Full ADI-20 dev, 10,806 clips (sha256 `525ecea4…`), 20-way.

**Reporting.**

- Casablanca validation (`UBC-NLP/Casablanca` revision `8951b1b88e28c1107142ced57967b8d16350951d`), 6,819 clips (manifest sha256 `5ed7a364…`). Macro-F1 over its 8 reference dialects. The model may predict any of the 20 labels. The one `audio_error` clip stays in the denominator and counts as wrong. It is scored only after every setting is frozen.
- Full ADI-20 dev, to measure the in-domain cost of KL.

**Not used.** The Casablanca test set (sealed) and the 200-clip dev pilot.

Casablanca validation is external development, not a fresh benchmark: the team has evaluated on it before.

## 6. Metrics and decision rule

**Primary metric.** Casablanca validation macro-F1 (8 reference dialects, unrestricted 20-way argmax), averaged over seeds.

**Confidence intervals.** The same paired bootstrap as E11-replication (`score_arms`): clips are resampled within each reference dialect, 2,000 rounds, RNG seed 117. Each resample is applied to every arm and seed, and the 95% percentile interval is reported. The statistic is the seed-mean macro-F1, or the seed-mean paired difference for a contrast. Per-seed deltas and mean ± SD are reported alongside. As a sensitivity check, the paired seeds are also resampled, to reflect training-draw variation.

**Secondary (reported, not used to decide).** Δ_FRZ, the interaction, the fine-tuning effect at each β, ADI-20 dev macro-F1 and accuracy, Casablanca accuracy, per-dialect precision, recall and F1 (including Jordanian recall; the JOR → SYR count is in each run's confusion matrix), mean posterior KL in nats on each set, and `FRZ-*` against `REF-L20`.

**Selection (done before any Casablanca scoring).** Train `FT-0` with seed 498 at encoder LR 1e-5, 3e-5 and 1e-4. Keep the highest full-dev macro-F1. Break ties by accuracy, then by the lower LR (arm C's rule). A run whose loss becomes non-finite is excluded. Only the control is tuned, so any KL gain arrives with the control holding the advantage. Selection runs are never scored on Casablanca.

**Gate.** The lower bound of Δ_FRZ's 95% CI must be above 0. If it is not, the shared loop has lost the frozen KL effect: stop, report it, and do not interpret Δ_FT.

**Keep KL for fine-tuned encoders** if all four hold:

1. the lower bound of Δ_FT's 95% CI is above 0;
2. the mean Δ_FT is at least +2.0 pp;
3. Δ_FT is positive in at least 4 of 5 seeds (8 of 10 after an extension);
4. on full ADI-20 dev, the lower bound of the 95% CI for `FT-KL` − `FT-0` macro-F1 is at least −1.0 pp.

**Drop KL for fine-tuned encoders** if either holds:

- the upper bound of Δ_FT's 95% CI is below +2.0 pp;
- condition 4 fails.

**Otherwise the result is inconclusive.** Run seeds 499–503 once (approved in advance here), recompute with 10 seeds, and apply the same rules. If it is still inconclusive, report that and drop KL, since no gain was shown.

**Why 2 pp.** The frozen Layer 20 gain was about 6 pp. A gain below a third of that does not justify an extra hyperparameter in a fine-tuned model. It is also E11-replication's practical threshold. This threshold can change during spec review, not after results arrive.

**Reading the interaction (descriptive).** If the keep rule passes and the interaction CI includes 0, the gain survives in full. If the keep rule passes and the interaction CI lies entirely below 0, the gain survives but shrinks.

## 7. Seeds

- **Selection:** 498 (`FT-0` only, three LRs), drawn with E11-replication's rule.
- **Reporting:** 493, 494, 495, 496, 497, the same draws as E11-replication, paired across all four arms. Each seed fixes the 1K draw, clip order, head initialization, VIB noise and encoder dropout.
- **Extension, only if inconclusive:** 499–503.
- No seed is dropped or replaced. Failed runs are reported as failed.

## 8. Estimated GPU-hours and GPU memory

These are planning estimates. The preflight stage measures step time and peak memory before launch, and this section is updated with the measured values.

Inputs: training clips average 8.8 s (max 30.0 s), so one pass over 1,000 clips is about 2.4 h of audio. A run is 1,000 updates × 32 clips = 32,000 one-clip steps through Layer 20. ADI-20 dev is 25.0 h of audio (longest clip 212.38 s). Casablanca validation is 8.0 h (longest 40.79 s).

| Item | Runs | GPU-h each | Total GPU-h |
| --- | ---: | ---: | ---: |
| Smoke and preflight | 1 | 1 | 1 |
| Frozen Layer 20 features (11 draws, dev and Casablanca validation: about 60 h of audio, inference only) | 1 | ~1–1.5 | ~1.5 |
| Frozen heads `FRZ-0`, `FRZ-KL`, `REF-L20-0`, `REF-L20-KL` on cached features | 20 | ~0 | < 0.5 |
| `FT-0` selection (3 LRs, seed 498, dev only) | 3 | ~3.5 | ~10.5 |
| `FT-0` and `FT-KL` reporting (5 seeds, dev and Casablanca) | 10 | ~3.5 | ~35 |
| **Base total** | | | **~49, request 50** |
| Extension, only if inconclusive (5 more seeds × 2 arms) | 10 | ~3.5 | +35 |

The 3.5 GPU-h per fine-tuning run assumes 0.15–0.3 s per one-clip forward and backward step in FP32 on an A100 or H100 (1.3–2.7 h, plus about 10% for running Layer 20 rather than 18), plus about 0.5 h of evaluation, rounded up.

**Memory.** One GPU per run, 40 GB or more recommended. Estimated peak for fine-tuning is 8–16 GB. About 4.0 GB covers the weights, gradients and AdamW state of the roughly 250M parameters up to Layer 20 (16 bytes per parameter). The rest is activations for the longest 30 s training clip at microbatch 1. Dev inference on the 212 s clip runs without gradients. Frozen arms need inference memory only.

Runs are independent, so 13 GPUs finish the base batch in about 4 hours of wall-clock time.

## 9. Entry point

The code is on `experiments/madry-batch-1`. It combines E11-replication's draw rule, standardizer, head loop and `score_arms` (notebook at `2528ee8`) with PR #18 arm C's fine-tuning trainer, gradient checks, preflight and resume logic (`a5cfbf3`). **Run commit:** the PR #26 commit the reviewer approves. Every `run_record.json` and `$RUNS_ROOT/env/commit-<stage>.txt` records the commit hash and whether the checkout was clean, so each result names its code version.

| File | What it does |
| --- | --- |
| `src/models/finetune_kl.py` | Encoder truncated after Layer 20, masked time mean, fixed standardization buffers, E11 head, parameter groups |
| `src/experiments/finetune_kl.py` | CLI: `draws`, `features`, `smoke`, `preflight`, `train`, `choose-lr`, `predict` |
| `src/analysis/paired_bootstrap.py` | Scoring, stratified paired bootstrap, contrasts and the §6 decision |
| `configs/finetune_kl/E11-FT.json` | Every fixed setting in §4–§7 |
| `scripts/run_E11-FT.sh` | Launcher for the stages below, with logs and environment capture |
| `tests/test_finetune_kl.py` | 14 CPU tests on a tiny random encoder |

**Setup.** Linux, Python 3.12, one GPU per process.

```bash
git clone --branch experiments/madry-batch-1 https://github.com/alizbeeb5/Arabic-Dialect-Identification.git
cd Arabic-Dialect-Identification && git checkout <approved commit>
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r environments/acoustic.txt && python -m pip check
python -m unittest discover -s tests -p "test_finetune_kl.py"

export DATA_ROOT=/absolute/path/Arabic-Dialect-Identification-data
#   ADI-20 audio:     $DATA_ROOT/audio/adi20_micro/c8da454c9f474bb075d3fe608940ee29e8ccfa43/
#   Casablanca audio: $DATA_ROOT/audio/casablanca/8951b1b88e28c1107142ced57967b8d16350951d/
#   (or set AUDIO_ROOT and CASABLANCA_AUDIO_ROOT)
export RUNS_ROOT=/absolute/path/runs/E11-FT
export CACHE_ROOT=/fast/local/disk/hf-cache        # optional, AraBEST download cache
export E11_REPLICATION_RUN=/absolute/path/results/E11-replication   # optional cross-checks
```

**Stages, in order.**

```bash
bash scripts/run_E11-FT.sh draws      # CPU. Regenerates the committed draws (git stays clean); checks them against E11-replication if set
bash scripts/run_E11-FT.sh features   # 1 GPU, ~1.5 h. Frozen Layer 20 features for the 11 draws, dev, Casablanca validation
bash scripts/run_E11-FT.sh smoke      # 1 GPU, minutes. Every arm on tiny subsets, reload check, overfit gate
bash scripts/run_E11-FT.sh preflight  # 1 GPU. Longest clips, peak memory, cached-vs-live check, hours per run
bash scripts/run_E11-FT.sh select     # FT-0, seed 498, encoder LR 1e-5 / 3e-5 / 1e-4, dev only; writes selection.json
bash scripts/run_E11-FT.sh report     # FRZ-0, FRZ-KL, REF-L20-0, REF-L20-KL, FT-0, FT-KL; seeds 493–497
bash scripts/run_E11-FT.sh analyze    # CPU. Bootstrap, contrasts and decision into results/E11-FT/
bash scripts/run_E11-FT.sh extend     # only if decision.json says inconclusive_run_extension; then analyze again
```

**Running in parallel.** Each run is independent. `SEEDS`, `ARMS` and `LRS` pick a subset, so each GPU gets one job:

```bash
LRS=3e-05 bash scripts/run_E11-FT.sh select        # one LR per GPU, then:
bash scripts/run_E11-FT.sh choose-lr
SEEDS=493 ARMS=FT-KL bash scripts/run_E11-FT.sh report
SEEDS="493 494 495 496 497" ARMS="FRZ-0 FRZ-KL REF-L20-0 REF-L20-KL" bash scripts/run_E11-FT.sh report  # minutes
```

Completed runs are skipped on a re-run. An interrupted fine-tuning run continues from its last `resume.pt` (every 100 updates) with `RESUME=1`.

**Guards.** Evaluation sets are a closed list in the config, and any manifest named "test" is rejected. Selection runs refuse every evaluation set except ADI-20 dev. Report and extend runs take the encoder LR only from `selection.json`. Manifest and draw hashes are checked before any fit.

**Tested so far.** On CPU with a tiny random Conformer and synthetic audio, the 14 tests cover:

- the full pipeline, from draws through analysis and reload;
- the draw rule, batch order and bootstrap, against the E11-replication notebook's own code;
- Layer 20 truncation, matching the full encoder's output;
- frozen and fine-tuned gradient behavior, and identical head initialization across arms;
- exact resume after an interruption;
- the smoke, preflight and selection guards.

The real draws were generated from the committed ADI-20 manifest. Not yet run: the pretrained 300M model on a GPU, real audio, timing and memory. The smoke and preflight stages are the first cluster steps.

## 10. Outputs to save

**Per run,** in `$RUNS_ROOT/<stage>/<arm>_seed<seed>/`:

- `config.json` and `run_record.json`: code commit and file hashes, config hash, training-draw digest, standardization hash, package versions, GPU type, encoder parameter hashes before and after, runtime and peak memory.
- `learning_curve.jsonl`: cross-entropy, KL, total loss and gradient norm every 10 updates.
- `predictions_dev.jsonl` and `predictions_casablanca_validation.jsonl`: one row per clip with all 20 logits, posterior KL and status. Failures stay as rows.
- `metrics_<set>.json`: accuracy, coverage, macro-F1, per-dialect precision, recall and F1, and the confusion matrix.
- `standardization.npz` and `model.pt`. Frozen-arm models are small and get committed. Fine-tuned models (about 1 GB each) stay on cluster storage, with their sha256 in `run_record.json`.

**Per stage,** in `$RUNS_ROOT/`: `features/*.npz` with provenance, `smoke/*/smoke.json` with `overfit_check.json`, `preflight/preflight.json`, `selection.json`, `logs/`, and `env/` (`pip freeze`, `pip check`, `nvidia-smi`, commit).

**Aggregate,** in `results/E11-FT/` (written by `analyze`):

- `summary.md` (the 2 × 2 table and the decision) and `decision.json` (every check and contrast).
- `metrics_per_seed.csv`, `per_dialect_metrics.csv`, `paired_deltas.csv` and `contrast_summary.csv` (clip CIs and seed-resampled CIs).
- `reference_vs_replication.csv`, when E11-replication's predictions are supplied.
- `selection.json` and `manifests/` (the 11 draws and `draws.json`).

Return the whole `$RUNS_ROOT` without the fine-tuned `model.pt` files, plus `results/E11-FT/`.

## Known limits

- β = 0.01 and 128 dimensions were chosen in E11 on the 200-clip dev pilot with frozen layers 6–18 at 4K, then carried over to Layer 20. They are not re-tuned here, by design. If KL is dropped, a β sweep for fine-tuned encoders is the natural follow-up.
- Casablanca has no recording or speaker IDs, so clip-level CIs may be too narrow if clips share recordings.
- The fine-tuned arms tune only the encoder LR. The update count stays fixed at 1,000.
- Layer 20 was chosen for the frozen encoder (EXP-02) and stays fixed. Fine-tuning trains layers 1–20 to make Layer 20 useful, and both fine-tuned arms share the tap, so the KL comparison stays matched. The result holds for this tap only. With frozen features the KL gain changed with the input (+10.07 pp for layers 6–18, +6.17 pp for Layer 20), so testing other taps under fine-tuning is a separate question.
- The shared loop uses batch 32, against 256 in E11-replication, so `FRZ-*` and `REF-L20` can differ slightly. The `FRZ-*` arms are the matched controls for the decision. `REF-L20` is context only.

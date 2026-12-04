# E11 replication on frozen AraBEST Layer 20

**Owner** Ali Zbeeb  

**Status** 1K run completed. Paired 4K follow-up pending.
**Primary budget** 1,000 labeled ADI-20 training clips

## Question and hypothesis

Does full Gaussian KL improve Casablanca validation macro-F1 over the same stochastic bottleneck trained with cross-entropy alone? The Layer 20 pilot found a gain of 6.17 macro-F1 percentage points over three draws. The mean-only penalty gained 5.51 points over the same baseline. The replication tests whether the full penalty helps on fresh training draws and measures its incremental contribution over mean shrinkage.

## Arms

All arms sample a diagonal Gaussian during training and predict from the posterior mean. Each arm uses the same 128-dimensional head and 20-class readout.

| Arm | Mean KL coefficient | Variance KL coefficient | AdamW decay |
|---|---:|---:|---:|
| Stochastic baseline | 0 | 0 | 0.01 |
| Full VIB | 0.01 | 0.01 | 0.01 |
| Mean-only penalty | 0.01 | 0 | 0.01 |
| Tuned weight decay | 0 | 0 | Select from 0.001, 0.01, 0.1 |

Choose decay by the highest average macro-F1 across seeds on full ADI-20 validation. Break ties in favor of the value nearest 0.01 on the log scale, then the smaller value. Reuse the stochastic baseline fit for the 0.01 candidate. With five seeds this design requires 25 unique head fits.

## Data and training

- Use five fresh draw seeds, `493–497`. For each seed and dialect, randomly permute the usable training clips without replacement. Use the first 50 clips per dialect for 1K and save the first 200 per dialect for the 4K follow-up. Save both ordered manifests and their hashes before fitting. Each draw supplies the same clips, normalization statistics, initialization, batch order, and Gaussian noise stream to every arm at that budget.
- Use frozen, valid-frame mean-pooled AraBEST Conformer Layer 20 features. Fit per-coordinate standardization on the selected training draw. Reuse the pilot head with a 256-unit GELU hidden layer, batch size 256, learning rate 0.001, and 1,000 AdamW updates. Use the final update for every arm.
- Use full ADI-20 validation for source scoring and weight-decay selection. Verify the 10,806 clips against `src/data/manifests/dev.jsonl` at the pinned revision. Score transfer on the same 6,819-row Casablanca validation manifest as the pilot. Score all arms on the same clip IDs and preserve the pilot's failure accounting. The new cache audit must verify coverage before training. Keep Casablanca test sealed.
- Pin the pilot preprocessing reference to repository commit `b64437a37e7eda2f1721a56860278640bf085bdd` and AraBEST revision `dff453e2b5f72f76211a523b1050691967e5a59b`. Pin ADI-20 Micro revision `c8da454c9f474bb075d3fe608940ee29e8ccfa43` and Casablanca revision `8951b1b88e28c1107142ced57967b8d16350951d`. Record the actual runner commit, manifest checksums, cache provenance, and software versions in the run record.

## Metrics and decision rule

Use unrestricted 20-class predictions on both cohorts. Macro-F1 averages over the 20 ADI-20 reference labels on source validation and the eight Casablanca reference labels on external validation. Also report accuracy, coverage, per-dialect precision and recall, confusion matrices, elapsed time, and the two empirical KL terms.

The primary contrast is full VIB minus the stochastic baseline at 1K on Casablanca validation. Compute macro-F1 separately for each model and seed, then average the five paired differences. For a 95% paired clip-bootstrap interval, resample clip IDs within each reference dialect and apply the same resample to every arm and seed. Report all five seed differences alongside the interval. The clip interval conditions on the trained heads. A sensitivity analysis can also resample the paired seeds to reflect training-draw variation.

- **Replicated direction.** The lower endpoint of the primary 95% interval is above zero.
- **Practical gain.** The direction replicates and the observed paired mean gain is at least 2 percentage points.
- **Choice of penalty.** Report full VIB minus mean-only, mean-only minus baseline, and full VIB minus tuned decay with paired intervals. If mean-only improves on the baseline and the incremental benefit from full VIB is small or uncertain, carry mean-only forward as the simpler candidate. Report uncertainty in the difference directly.

## Within-dialect corpus diagnostic

Tabbara, Fahs, and Assaad study when an information bottleneck optimized at stationarity remains effective as a finite-state ergodic source approaches its stationary distribution. That result motivates asking how representations behave under a change of corpus. The guarantees rely on their Markov-source assumptions. [Tabbara et al.](https://arxiv.org/abs/2610.25952)

After fitting the dialect heads, extract the 128-dimensional posterior means for the β=0, mean-only, and full-VIB arms. Reuse the three archived EXP-04 fit and holdout folds for every head seed and arm. The folds balance all 16 corpus-by-dialect cells, with 48 clips per cell for probe fitting and 16 for holdout. Verify clip membership in ADI-20 or Casablanca validation, and check group-ID separation using the archived assignments. Standardize on the probe fit fold and fit a logistic corpus classifier with `C=1`. Report held-out accuracy and AUROC for the balanced cohort and for each dialect. Compare arms within the same head seed and fold. Report recording-group metadata coverage alongside the scores.

This diagnostic tests whether a gain in dialect macro-F1 accompanies a drop in corpus predictability. The scores measure what this probe recovers from the inference representation. The diagnostic uses development data and sits outside model selection and the primary replication decision rule.

## Execution and outputs

Run the [KL-control notebook](../../notebooks/research/ADI20_E11_Layer20_KL_Controls_Kaggle.ipynb) in replication mode from the repository root. Place the pooled-feature cache or `adi20_research_cache.zip` under `inputs/` and the unchanged EXP-04 results archive at `inputs/adi20_research_20261128-120842-080928.zip`. Use an environment with the notebook's existing AraBEST dependencies, PyTorch, and Jupyter nbconvert.

```bash
mkdir -p results/E11-replication
E11_REPLICATION=1 \
E11_BUDGETS=1000 \
E11_RUNNER_COMMIT="$(git rev-parse HEAD)" \
E11_CACHE_INPUT="$PWD/inputs" \
E11_EXP04_ARCHIVE="$PWD/inputs/adi20_research_20261128-120842-080928.zip" \
E11_OUTPUT_ROOT="$PWD/results/E11-replication" \
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
  --output E11-replication.executed.ipynb --output-dir "$PWD/results/E11-replication" \
  notebooks/research/ADI20_E11_Layer20_KL_Controls_Kaggle.ipynb
```

Set `E11_SKIP_CORPUS_PROBE=1` to run the head comparison without the historical EXP-04 folds. The runner records an empty probe-fold list for that run.

Add `E11_PREFLIGHT_ONLY=1` to check the input coverage and archived folds before fitting. If preflight finds missing embeddings, supply compatible cached rows or use `E11_ENCODE_MISSING=1` with the project’s dataset access configured. The runner records feature-extraction time and peak CUDA memory when it encodes missing rows, and time and peak CUDA memory for each head fit. Cluster GPU-hour and memory estimates are pending the first measured run.

Save the run config, ordered draws, evaluation manifest checksums, cache report, fitted heads and standardizers, per-clip predictions, per-seed metrics, paired contrasts and intervals, selected decay, timing and memory results, and corpus-probe predictions, metrics, and paired differences under `results/E11-replication/`.

## 4K follow-up

Repeat the comparisons at 4,000 labels after the 1K run. Each 4K draw contains all 1,000 clips from its matching seed's 1K draw and adds 150 new clips per dialect. Verify subset membership by clip ID before fitting. Select weight decay at each budget using full ADI-20 validation. For each seed, subtract the 1K full-VIB gain over the stochastic baseline from its 4K gain. Report those paired differences and their clip-bootstrap interval using shared Casablanca validation resamples across both budgets. Report optimizer updates and effective passes over the data when interpreting the change in KL benefit.

Use `E11_BUDGETS=1000,4000` for a joint run that produces the paired cross-budget interval. The joint run fits the 1K heads again on the same pinned draws.


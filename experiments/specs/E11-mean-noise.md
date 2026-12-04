# E11 ablation of mean shrinkage and training noise

**Owner** Ali Zbeeb  

**Status** 1K run completed. Paired 4K follow-up pending.
**Primary budget** 1,000 labeled ADI-20 clips

## Question

Does penalizing the bottleneck mean improve transfer by itself? Does training with Gaussian noise change that effect? In the Layer 20 pilot, the mean penalty recovered 5.51 macro-F1 points of full VIB's 6.17-point gain over the stochastic baseline. Both heads sampled clip-dependent noise. A deterministic comparison isolates mean shrinkage, and a fixed-noise comparison tests whether an unlearned noise level changes its effect.

## Arms

Let `mu(h)` be the 128-dimensional posterior mean. Train the classifier on the representation below, and use `mu(h)` for inference in every arm. The mean penalty is `0.01 × 0.5 × ||mu(h)||²`, summed over latent dimensions and averaged over the batch.

| Training representation | Mean penalty off | Mean penalty on |
|---|---|---|
| **Deterministic.** `z = mu(h)` | Cross-entropy | Cross-entropy + mean penalty |
| **Fixed noise.** `z = mu(h) + epsilon`, with `epsilon ~ N(0, I)` | Cross-entropy | Cross-entropy + mean penalty |
| **Shared learned variance.** `z = mu(h) + sigma × epsilon`, with one learned standard deviation per latent coordinate shared across clips | Cross-entropy | Cross-entropy + mean penalty |

The fixed-noise standard deviation is 1. Initialize shared `log(sigma²)` at zero, clamp it to the pilot range `[-12, 8]`, and train it through cross-entropy. Use the same sampled standard-normal draws in corresponding stochastic arms. Use saved predictions from the replication's full-VIB and stochastic β=0 heads for the clip-dependent variance reference comparisons. The 1K ablation adds 30 head fits across the five seeds.

## Matched training setup

Use the same frozen mean-pooled AraBEST Layer 20 features, 256-unit GELU projection, 128-dimensional bottleneck, linear 20-way classifier, and train-only feature standardization as the replication. Match the draws, head initialization, batch order, optimizer, gradient clipping, and 1,000-update budget. Use AdamW decay 0.01 on all trainable parameters. The same classifier decay matters because shrinking `mu(h)` and scaling up the classifier can preserve logits. Record latent norm and classifier weight norm to see whether the penalty mainly rescales those layers. [Replication spec](https://github.com/alizbeeb5/Arabic-Dialect-Identification/blob/18163ffe5c779f16acd940475332be6eb38f1e84/experiments/specs/E11-replication.md)

## Data and evaluation

Start with the five frozen 1K draws from the replication, seeds `493–497`. Evaluate on full ADI-20 validation and full Casablanca validation, using the replication's unrestricted 20-way prediction and macro-F1 conventions. Use full ADI-20 validation for any predeclared selection. Keep Casablanca test sealed. Carry the six arms to the nested 4K draws after the 1K comparison.

## Contrasts and interpretation

1. **Mean penalty without noise.** Compare mean penalty on against off in the deterministic pair. A positive paired 95% interval supports a benefit from mean shrinkage alone in this recipe. Use the replication's 2-point observed-effect threshold for a practically meaningful gain.
2. **Mean penalty with noise.** Measure the same on-minus-off effect separately in the fixed-noise and shared-variance pairs. Contrast each gain directly with the deterministic gain using a paired difference of differences. A positive interaction interval supports a larger shrinkage benefit with that noise condition. An interval spanning zero leaves the interaction unresolved.
3. **Noise by itself.** Compare fixed noise and shared learned variance separately against the deterministic baseline with the mean penalty off. Report how the six arms compare with the replication's full VIB and stochastic β=0 references as context.

Report macro-F1, accuracy, coverage, and per-dialect precision and recall on both validation cohorts. For the Casablanca contrasts, report paired seed differences and paired stratified clip-bootstrap intervals using shared resamples across arms. Also report mean latent norm, classifier weight norm, learned variance, and the post-fit EXP-04 corpus probe on the same archived folds. Corpus scores are secondary diagnostics.

## Run and outputs

Use the [E11 notebook](../../notebooks/research/ADI20_E11_Layer20_KL_Controls_Kaggle.ipynb) with the same cached features and EXP-04 archive as the replication. Run the command from the repository root in the same PyTorch and Jupyter environment.

```bash
mkdir -p results/E11-mean-noise
E11_MEAN_NOISE=1 \
E11_BUDGETS=1000 \
E11_RUNNER_COMMIT="$(git rev-parse HEAD)" \
E11_CACHE_INPUT="$PWD/inputs" \
E11_CACHE_ROOT="$PWD/results/E11-replication/cache" \
E11_EXP04_ARCHIVE="$PWD/inputs/adi20_research_20261128-120842-080928.zip" \
E11_OUTPUT_ROOT="$PWD/results/E11-mean-noise" \
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
  --output E11-mean-noise.executed.ipynb --output-dir "$PWD/results/E11-mean-noise" \
  notebooks/research/ADI20_E11_Layer20_KL_Controls_Kaggle.ipynb
```

Set `E11_SKIP_CORPUS_PROBE=1` to run the head comparison without the historical EXP-04 folds. The runner records an empty probe-fold list for that run.

Set `E11_REFERENCE_RUN` to the absolute path to a completed Experiment 1 run directory containing `protocol.json` and the budget-specific predictions to include reference comparisons. The runner verifies the cohort, ordered draw hashes, and training configuration before using those predictions. Run with `E11_PREFLIGHT_ONLY=1` first to check cache coverage and fold assignment. If embeddings are missing, supply the compatible cache or use `E11_ENCODE_MISSING=1` with dataset access configured. Use `E11_BUDGETS=4000` for the nested follow-up.

The runner writes the protocol, ordered draw hashes, checkpoints, predictions, per-seed metrics, contrast intervals, learned per-coordinate variance, probe results, and timing under `results/E11-mean-noise/`. Cluster GPU-hours and peak memory can be estimated from the first measured fit in each noise condition.

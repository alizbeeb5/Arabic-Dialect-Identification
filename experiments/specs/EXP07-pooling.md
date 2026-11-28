# EXP-07 matched mean versus attention pooling

**Owner** Ali Zbeeb  
**Status** Draft for MadryLab Batch 1  
**Primary budget** 1,000 labeled ADI-20 clips

## Question and hypothesis

Does learning which speech frames to weight improve transfer relative to uniform frame averaging? Attention may help if some frames carry more dialect information. At 1K labels, it may also favor source-specific cues. Compare two pooling methods with a common head and cross-entropy objective.

| Arm | Frame weights |
| --- | --- |
| Mean pooling | Uniform over valid frames |
| Attention pooling | Softmax of one learned linear score per valid frame |

Use zero weight for padding. Initialize the attention weights at zero so the first attention forward pass reproduces mean pooling. Both arms produce a vector of the same dimension. Use a bias-free attention scorer, since a constant score shift cancels in the softmax. Keep the LayerNorm, 256-unit GELU classifier and 20-way output from the existing EXP-07 implementation. Train both arms from the same classifier initialization.

## Data and training

Use the frozen AraBEST checkpoint and preprocessing pinned in [E11 replication](E11-replication.md), preserving the frame-level Conformer Layer 20 output for each clip. Both pooling arms consume the same frames, masks, and storage precision. Use the five saved E11 1K draws, seeds `493–497`. Match batch order, optimizer, gradient clipping, training budget and checkpoint rule. Start with the existing EXP-07 recipe of 1,000 updates and a nominal batch size of 32. Use the final update for every arm. The primary comparison has 10 fits. Any 4K follow-up reuses the nested E11 draws.

Run on full ADI-20 validation and full Casablanca validation. Any setting selection uses only full ADI-20 validation. Use common clip IDs and identical failure accounting, and keep Casablanca test sealed.

## Metrics and decision rule

Use unrestricted 20-way predictions. Compare on 20-label macro-F1 for full ADI-20 validation and the eight reference dialects for Casablanca validation. Report accuracy, coverage, per-dialect precision and recall, and the five paired attention-minus-mean differences. Bootstrap the mean paired difference over clips within reference dialect using the same resamples across arms and seeds. Report extraction and head-fit GPU time separately, plus peak memory, parameter count, and inference time on matched batches.

Carry attention forward if its mean Casablanca validation gain is at least 2 percentage points and the lower endpoint of its paired 95% interval is above zero. Report smaller or uncertain gains with their intervals and use mean pooling as the default for E11. Inspect these results without changing the bottleneck configuration.

## Entry point, compute, and outputs

The starting point is `exp07()` and `PoolingHead` in the [AraBEST experiments notebook](../../notebooks/research/ADI20_AraBEST_All_Experiments_Kaggle.ipynb). The existing `RUN = (7,)` path is suitable for a pilot of the frame cache or pooling mechanism. The Batch 1 run needs the two-arm configuration, Layer 20 frames, the E11 draw manifests, zero-initialized attention, and the full validation cohorts. The exact cluster command is pending that adaptation.

The pooled E11 cache stores one vector per clip. Cache the selected tap's frames once and reuse them across arms and seeds. Preflight frame counts and storage, then time extraction on 100 clips and one matched training batch to estimate GPU-hours and peak memory. Load frames in batches if full-cohort materialization exceeds host memory. If the initial batch size exceeds GPU memory, select one feasible batch size from the smoke run before fitting either arm and record it.

Save the runner and encoder revisions, manifest and frame-cache digests, masks or sequence lengths, fitted heads, clip predictions, paired intervals, and resource measurements under `results/EXP07-pooling/`.

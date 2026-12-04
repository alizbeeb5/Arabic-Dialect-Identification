# MadryLab Batch 1 evidence

The MadryLab batch used archived E11 settings. The head comparisons used five balanced 1K draws (493–497), frozen AraBEST Layer 20 representations, full ADI-20 development, and full Casablanca validation with one failed decode counted as an error.

| Experiment | Main result | Supporting record |
| --- | --- |
| E11 replication | VIB gained 3.43 macro-F1 pp [2.96, 3.89] over stochastic β = 0 on Casablanca. Five of five draws improved. | [Protocol, metrics, and matrices](../results/E11-replication/) |
| Mean/noise factorial | The deterministic mean penalty gained 3.10 pp [2.63, 3.56] on Casablanca. Fixed noise alone gained 0.15 pp. | [Protocol, metrics, and matrices](../results/E11-mean-noise/) |
| Mean vs. attention pooling | Attention changed Casablanca macro-F1 by −0.08 pp [−0.44, 0.27] and ADI-20 development macro-F1 by +0.83 pp [0.56, 1.11]. The transfer recipe retained mean pooling. | [Experiment design](../experiments/specs/EXP07-pooling.md) · [Manuscript](../paper/ADI20_Paper_Draft.pdf) |
| ARCADE cohort audit | Three dialects met the preregistered floor of 50 clips and five recording groups. The protocol calls for at least four qualifying dialects. The audit queued 427 clips for review. | [Screening rules](../experiments/specs/E11-external-transfer.md) · [Manuscript appendix](../paper/ADI20_Paper_Draft.pdf) |

The pooling and ARCADE entries summarize the cluster report. Their original run exports are outside the public checkout.

## Attention-pooling comparison

The team fit ten heads across the same five training draws. The two pooling arms used cached Layer 20 frames, a LayerNorm and 256-unit GELU classifier, batch size 32, and 1,000 updates. Attention started with uniform frame weights and matched the mean-pooling head’s initial logits. Both arms shared classifier initialization and batch order per draw.

| Validation cohort | Mean pooling | Attention pooling |
| --- | ---: | ---: | --- |
| Casablanca | 0.5469 | 0.5461 |
| ADI-20 | 0.7105 | 0.7189 | +0.73, +0.35, +0.91, +1.15, +1.03 |

Intervals are paired 95% clip-bootstrap intervals conditional on the fitted heads. Each head fit took about 17 seconds on the reference GPU. Those numbers cover head fitting after feature extraction.

## ARCADE eligibility audit

ARCADE-full revision `9bc8458288eb8290b9c676e3b1065803970581a0` supplied 6,907 annotation rows, consolidated to 3,790 clips. The automated audit marked 451 clips eligible, 427 for additional review, and 2,912 excluded. Algerian, Egyptian, and Moroccan cleared the required per-dialect sample and recording-group floors. The eligibility decision held back model scoring until an additional dialect qualifies and the cohort is frozen.

The audit found zero overlaps by available video IDs and exact encoded or decoded-audio hashes. Recording identifiers were incomplete and speaker labels were unavailable. The embedding near-duplicate screen found zero candidates above cosine 0.995 against the 22,458-clip pooled E11 cache. This screen covers the cache and leaves the rest of source training and encoder pretraining exposure open.

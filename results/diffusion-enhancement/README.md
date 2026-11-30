# SGMSE+ speech enhancement for dialect identification

This experiment tested whether diffusion-based speech enhancement at inference time improves dialect identification with a frozen AraBEST-RQ encoder and a learned layer-mixture classifier.

The classifier trained on 2,000 raw ADI-20 Micro clips (100 per dialect) for 1,000 updates with seed 490. All three conditions used that classifier and the same evaluation clips. SGMSE+ ran for 10 steps per 8-second window with 0.25 seconds of overlap. Fusion averaged the raw and enhanced 20-class probabilities with equal weights.

| Development cohort | Input | Correct | Accuracy | Macro-F1 | Accuracy change vs. raw |
| --- | --- | ---: | ---: | ---: | ---: |
| ADI-20 pilot | Raw | 172/200 | **86.00%** | **0.8626** | — |
| ADI-20 pilot | Enhanced | 142/200 | 71.00% | 0.7116 | −15.00 pp |
| ADI-20 pilot | 50/50 fusion | 168/200 | 84.00% | 0.8438 | −2.00 pp |
| Balanced Casablanca | Raw | 437/800 | **54.63%** | **0.6021** | — |
| Balanced Casablanca | Enhanced | 376/800 | 47.00% | 0.5077 | −7.63 pp |
| Balanced Casablanca | 50/50 fusion | 432/800 | 54.00% | 0.5860 | −0.63 pp |

Coverage was 100% in every condition. The ADI-20 pilot had 10 clips per dialect across 20 dialects. Casablanca had 100 clips per dialect across eight dialects. Predictions used the full 20-class output on both cohorts. Macro-F1 averaged over the reference dialects present in each cohort.

On ADI-20, enhancement recovered 6 raw errors and overturned 36 correct raw predictions. Fusion recovered 5 and overturned 9. On Casablanca, enhancement recovered 58 and overturned 119. Fusion recovered 36 and overturned 41.

Raw audio had the highest accuracy and macro-F1 on both development cohorts. The experiment used one seed, one enhancement configuration, and a classifier trained on raw audio. Training on enhanced audio remains untested.

## Reproduce

Run all cells in the [Kaggle notebook](../../notebooks/pilots/ADI20_Diffusion_Enhancement_Kaggle.ipynb) with an internet-enabled GPU session and the default settings. The notebook generates the fixed cohorts and exports `ADI20_Diffusion_Results.zip`. The [protocol](protocol.json) records checkpoint revisions, clip ID hashes, and enhancement settings.

[Metrics and paired outcomes](metrics.csv) · [Per-dialect recall](per_dialect_recall.csv) · [Nonzero confusion counts](confusion_counts.csv)

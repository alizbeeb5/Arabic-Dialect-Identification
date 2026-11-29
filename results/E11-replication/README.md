# MadryLab replication, 1,000 labels

Five fresh class-balanced draws (493–497), frozen AraBEST Conformer 20, 128 latent dimensions. The 20-way classifiers use posterior-mean inference. Casablanca validation has 6,819 reference rows, including one known failed decode. Source validation has 10,806 clips. All 45 reported macro-F1 and accuracy pairs agree with the archived confusion matrices.

| Casablanca validation contrast | Mean gain in macro-F1, pp | Original 95% clip interval | Positive draws |
|---|---:|---:|---:|
| Full VIB vs stochastic β=0 | 3.43 | [2.96, 3.89] | 5/5 |
| Mean-only KL vs stochastic β=0 | 2.92 | [2.44, 3.39] | 5/5 |
| Full VIB vs mean-only KL | 0.52 | [0.15, 0.86] | 3/5 |
| Full VIB vs source-selected AdamW decay | 3.34 | [2.87, 3.79] | 5/5 |

Mean-only KL here retains sampled clip-dependent training noise. The original intervals condition on the fitted heads and resample individual clips within reference dialect. Corpus probe and paired episode-and-seed intervals await the saved heads and per-clip predictions. The historical three-seed pilot is in [KL controls](../e11-vib/kl-controls/README.md).

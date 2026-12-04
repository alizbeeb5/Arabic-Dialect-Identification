# Variational Information Compression for Cross-Corpus Arabic Dialect Identification

Ali Zbeeb · Fatima Karnib · Haidar Madi

American University of Beirut · EECE 490

Does a variational information bottleneck (VIB) help a dialect classifier transfer to a new speech collection when labeled source audio is scarce? We train matched classifier heads on frozen AraBEST features from ADI-20 Micro and evaluate them on Casablanca validation. A speech archive could use this evidence to prioritize which tagging models to test before spending money on annotation or asking reviewers to correct dialect labels.

[Course manuscript](paper/ADI20_Paper_Draft.pdf) · [Final presentation](presentation/EECE490_10_Minute_Talk.pdf) · [Reproduction and model access](docs/reproduction.md)

## Main results

| Frozen AraBEST features | Training labels | Paired comparison on full Casablanca validation | Macro-F1 gain |
| --- | ---: | --- | ---: |
| Average of layers 6–18 | 1,000 | Full VIB vs. same-width stochastic head, β = 0 | +10.07 ± 2.81 pp |
| Average of layers 6–18 | 4,000 | Same comparison | +4.60 ± 0.57 pp |
| Average of layers 6–18 | 16,000 | Same comparison | +1.17 ± 0.28 pp |
| Layer 20 | 1,000, five fresh draws | Full VIB vs. same-width stochastic head, β = 0 | +3.43 pp [2.96, 3.89] |
| Layer 20 | 1,000, same five fresh draws | Deterministic latent mean penalty vs. matched unpenalized head | +3.10 pp [2.63, 3.56] |

The first three rows report paired seed mean ± sample SD across seeds 490–492. The fresh runs use seeds 493–497 and report 95% paired clip-bootstrap intervals conditional on the fitted heads. The classifiers can predict any of the 20 source labels. Casablanca macro-F1 averages the eight reference dialects, with 6,819 clips in the denominator including one failed decode. Earlier work used Casablanca validation, so these results support a conclusion on external development data.

Mean shrinkage helped in all five fresh draws without training noise. Fixed noise alone added 0.15 pp. The fresh VIB comparison raised Jordanian recall from 1.60% to 3.51% and lowered Mauritanian F1 by 1.12 pp. Carry the deterministic mean-penalty head, full VIB, and their matched controls into an audited second-corpus evaluation. Keep human review for dialect tagging. See the [full results](results/README.md) and [class-level evidence](results/E11-replication/replication_20261129-145442-581922/per_dialect.csv).

## Verify or rerun

Clone the repository and run the following from its root with Python 3.10 or later. The replay requires only the standard library and the committed CSV files.

```bash
git clone https://github.com/alizbeeb5/Arabic-Dialect-Identification.git
cd Arabic-Dialect-Identification
python scripts/replay_e11.py
```

This recomputes accuracy, macro-F1, and coverage from 105 fresh-run confusion matrices, checks source-only AdamW selection and paired effects, and recalculates the original E11 gains from archived per-seed scores. For a GPU refit, follow the [Kaggle or Colab setup](docs/reproduction.md). The notebooks specify the pinned AraBEST checkpoint, dataset revisions, and feature-cache options. Head checkpoints can be regenerated from the runs. The reproduction guide lists the archived inputs and explains which results can be replayed from a fresh clone.

## Project structure

| Location | Contents |
| --- | --- |
| [paper/](paper/) and [presentation/](presentation/) | Named course manuscript, LaTeX source, and final presentation PDF |
| [results/](results/) and [reports/](reports/) | Per-seed results, confusion matrices, paired comparisons, and cohort audits |
| [notebooks/research/](notebooks/research/) and [experiments/specs/](experiments/specs/) | GPU workflows and matched experiment protocols |
| [src/](src/), [configs/](configs/), and [tests/](tests/) | Data preparation, baseline and model code, evaluator, and software checks |
| [data/manifests/](data/manifests/) and [environments/](environments/) | Published cohort metadata and runtime dependencies |
| [NADI-49.66/](NADI-49.66/) | Separate NADI 2026 post-evaluation ensemble with its own benchmark protocol |

## Team contributions

- **Ali Zbeeb** developed the data and evaluation workflow, led the E11 and KL-control studies, and integrated the results and manuscript.
- **Fatima Karnib** developed AraBEST feature extraction, acoustic classifiers, layer-mixture and dialect-direction analyses, and contributed to the Casablanca audit.
- **Haidar Madi** developed the pilot splits, MFCC/SVM baseline, text scaling, and fixed log-space fusion, and packaged the NADI ensemble.

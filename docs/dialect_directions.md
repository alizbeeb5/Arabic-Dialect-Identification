# Dialect directions: the refusal-direction method applied to dialect ID

Run it part by part, one question per notebook, in [notebooks/research/dialect_directions/](../notebooks/research/dialect_directions/):

| Part | Question | Notebook | Status |
| --- | --- | --- | --- |
| 1 | Is each dialect a direction, and at which layer is it clearest? | [Part1_Is_Each_Dialect_A_Direction.ipynb](../notebooks/research/dialect_directions/Part1_Is_Each_Dialect_A_Direction.ipynb) | Ready |
| 2 | Do the directions follow geography? | [Part2_Do_Directions_Follow_Geography.ipynb](../notebooks/research/dialect_directions/Part2_Do_Directions_Follow_Geography.ipynb) | Ready |
| 3 | Does the 16K classifier depend on these directions? (remove them) | [Part3_Remove_The_Directions.ipynb](../notebooks/research/dialect_directions/Part3_Remove_The_Directions.ipynb) | Ready |
| 4 | Can adding a direction turn one dialect into another? (steering) | [Part4_Steer_Between_Dialects.ipynb](../notebooks/research/dialect_directions/Part4_Steer_Between_Dialects.ipynb) | Ready |
| 5 | Are they dialect directions, or corpus and clip-length directions? | | After Part 1 |

Part 1 reads the feature cache and saves `part1_bundle.npz`. Parts 2–5 load only that bundle.
Parts 2–5 correspond to E2–E5 below. E6 (Casablanca) and Phase 2 (edits inside the encoder) are
out of scope for now; their sections below are kept for reference. The all-in-one Phase 1 notebook,
[ADI20_Dialect_Directions_Colab.ipynb](../notebooks/research/ADI20_Dialect_Directions_Colab.ipynb),
runs E1–E6 in a single pass.

**Result role:** an analysis of the frozen AraBEST-RQ representation for the paper. It is not a new
classifier and it does not choose between models. Dev is used only to evaluate directions that were
fitted on training clips. Casablanca validation appears only as a diagnostic, and Casablanca test
stays reserved ([evaluation_access.md](evaluation_access.md)).

## The idea

Arditi et al. (NeurIPS 2024, *Refusal in Language Models Is Mediated by a Single Direction*) took
the mean hidden state on harmful prompts minus the mean on harmless prompts, at one layer and token
position, and normalized it to unit length. Removing that direction from the hidden states,
`h − (h·r̂) r̂`, stopped refusals. Adding it made the model refuse harmless requests. Mohamad
Karnib's experiment notes on Arabic safety repeat the extraction for Arabic prompts and pick the
layer by validation AUC ([Karnib, 2026](https://mohamadkarnib.com/arabic-safety)).

The same recipe works for any concept with labelled examples. For us the concept is the dialect,
the hidden state is a mean-pooled AraBEST layer, and the "behavior" is the dialect head's prediction.

| Refusal paper | This project |
| --- | --- |
| Residual stream at the last prompt token | Mean-pooled AraBEST layer, z-scored per dimension |
| Harmful vs harmless | One dialect vs the other 19; also pairs such as JOR vs SYR, and MSA vs dialects |
| r = μ_harmful − μ_harmless | r_d = μ_d − mean of the other 19 centroids |
| Layer chosen by validation AUC | Layer chosen by grouped CV on the fit clips (dev never chooses) |
| Directional ablation | The same edit on the 16K head's input (Phase 1) or inside the encoder (Phase 2) |
| Activation addition | Add α (μ_B − μ_A) to clips of dialect A |
| Refusal rate | Per-dialect recall of the 16K head |

Mean pooling is linear, so a direction in pooled space is also a direction in frame space. Removing
it from every frame removes it from the pooled vector. That is why Phase 2 can apply the
Phase 1 directions frame by frame inside the encoder.

## Hypotheses and what would count against them

| | Hypothesis | Supported if | Against it if |
| --- | --- | --- | --- |
| H1 | Each dialect is readable along one direction | Dev one-vs-rest AUC is high for most dialects at the best layer, and directions are stable across split halves | AUC near 0.5 for many dialects, or split-half cosine low (directions are noise) |
| H2 | Dialect information sits in a small subspace | Removing the 19 directions drops the *frozen* head close to chance while 19 random directions cost little, and *nonlinear* classifiers retrained after removal (quadratic, RBF SVM) also stay near chance | Retrained nonlinear classifiers recover much of the accuracy after removal (dialect survives in another form). A retrained *linear* classifier cannot decide this, because it is at chance by construction |
| H3 | The geometry follows geography | Within-region cosine exceeds between-region cosine (permutation p < 0.05); dendrogram agrees with regions | No region structure, or clusters follow corpus (BAH/TUN/MSA together) instead |
| H4 | Directions are dialect, not recording | Low correlation with clip length and loudness within a dialect; AUC holds on length-matched clips; new-corpus dialects are not unusually separable from their regional neighbours | The opposite. The directions would then be partly corpus or channel directions |

Report all four, whatever they show. A negative H2 is a finding about how distributed dialect is in
self-supervised speech features. A negative H4 for BAH, TUN or MSA is a dataset finding worth
stating in the paper.

## Phase 1: cached features (this notebook)

Everything runs on the shared pooled cache (`adi20_research_cache`, 26 layers × 848). No encoder
pass is needed if the fit clips and full dev are cached.

| Step | What it computes | Main output |
| --- | --- | --- |
| E1 layer sweep | Per layer: dev AUC per dialect, nearest-centroid / shrinkage-LDA / logistic-probe balanced accuracy, Fisher ratio, split-half cosine. L\* = best grouped-CV nearest-centroid accuracy on the fit set | `e1_layer_sweep.png`, `e1_auc_heatmap.png` |
| E2 geometry | 20 × 20 cosine matrix at L\*, average-linkage dendrogram, region permutation test, ARI against the 7 regions, share of each dialect's direction explained by its region | `e2_geometry.png` |
| Readouts | Logistic probe at L\*; the 16K heads' mixed input `u = Σ w_l z_l`. Head check against the archived pilot accuracies (0.905 / 0.885 / 0.905). Principal angles between the head's decision subspace and the centroid subspace | `readout_spaces.csv` |
| E3 ablation | Remove the 19 directions / 19 random / top-19 PCs / LEACE / keep only the 19. Frozen head and a retrained probe. One-direction-at-a-time matrix and where flipped clips go | `e3_erasure.png`, `e3_single_direction_ablation.png` |
| E4 steering | α (μ_B − μ_A) for the six most frequent confusions and dialects → MSA; α50 and d′ | `e4_steering.png` |
| E5 confounds | Within-dialect ρ of direction score with log duration and log RMS; AUC on 3–10 s clips; pairwise AUCs inside Gulf and Maghreb with and without BAH/TUN | `e5_confounds.csv`, `e5_regional_pairs.csv` |
| E6 Casablanca | Only if all 6,818 usable clips are cached. Direction transfer, the 8 shift vectors and their mutual cosine, cos(Δ_JOR, μ_SYR − μ_JOR), label-free and oracle re-centering | `e6_*.csv`, `e6_casablanca_jor_syr.png` |

### How to run

1. Open the notebook in Colab. A CPU runtime is enough if the cache is complete. Otherwise use an
   L4 or A100.
2. For the 16K-head readout, put `adi20_8k_vs_16k_results.zip` in
   `MyDrive/Arabic-Dialect-Identification-data/colab_inputs/`. This is the file the full-dev
   notebook already uses. Without it, E3–E4 use the probe.
3. Leave `FIT_SET = "train_scaling_2000"` for the first run. 100 clips per dialect (5 h of audio)
   are encoded if they are not cached yet. The notebook prints a time estimate after the first
   200 new clips.
4. *Run all.* Once features are cached, the analysis should take roughly 10–20 minutes, mostly
   logistic-regression fits.
5. For paper figures, run again with `FIT_SET = "train_scaling_16000"`, which needs
   `ADI20_8K_16K_Training_Inputs.zip` in `colab_inputs`. The 16K clips (about 40 h of audio) must
   be encoded if they are not cached. The probe sweep then takes several times longer
   (26 logistic fits on 16,000 clips).

### What to check first

1. The head check passes (pilot accuracies reproduce). If it fails, nothing in E3–E4 is usable.
2. Split-half cosine at L\* is well above 0.5. If not, the fit set is too small; use the 16K set.
3. The random-direction arm barely moves accuracy. If it does, the edit itself is broken.
4. A retrained *linear* probe sits at about 5% balanced accuracy after removing the 19 directions
   or after LEACE. Both edits make the 20 class means identical on the fit set, and with equal
   means no linear classifier can beat a constant there. So this is a sanity check of the edit,
   not evidence about where dialect information lives. Dev should be close to 5%.

### Reading the ablation results

| Frozen head after removing the 19 directions | Nonlinear classifiers retrained after removal | Interpretation |
| --- | --- | --- |
| Near chance | Near chance | Dialect is concentrated in the 19-dimensional centroid subspace, as far as these classifiers can see |
| Near chance | Well above chance | The head relies on these directions, but dialect survives in another, nonlinear form |
| Still high | (any) | The head reads dialect through other directions (check the principal angles) |

Part 3 retrains two nonlinear classifiers on the edited features:

- a **quadratic** one: logistic regression on each value and its square;
- an **RBF SVM**.

Both are validated first on a built-in synthetic control. When dialects differ only in how spread out the clips are, the quadratic classifier recovers them and the SVM partly does. When dialects differ only in their means, both stay at chance after removal. A small MLP was tried and dropped: it missed the spread-only information entirely (5.5% against 100% for the quadratic classifier). A nonlinear null result therefore only rules out the kinds of pattern the control shows the classifier can find.

A linear head steered along a centroid difference always flips eventually, so E4 alone proves
little. Its useful numbers are how small α50 is, whether clips land in B rather than a third
dialect, and whether α50 tracks d′.

## Phase 2: edits inside the encoder (next step)

Phase 1 edits the classifier's input. The closer analogue of Arditi et al. is to edit the hidden
states at one Conformer block and let the remaining blocks run. Then the downstream layers, which
were never trained on dialect labels, decide whether the edit survives. Build this after Phase 1,
because the layer and the directions come from Phase 1's `directions.npz`.

Design:

- **Clips:** 50 dev clips per dialect (1,000 clips), each encoded alone so no padding enters the
  attention.
- **Edit:** a forward hook on Conformer block ℓ (the module whose output is cached as
  `conformer_ℓ`). The directions live in z-scored space, z = (h − m) / s. For a unit direction r̂,
  ablation is applied per frame as `h' = h − s ⊙ (((h − m) / s) · r̂) r̂`, and steering as
  `h' = h + α s ⊙ (μ_B − μ_A)`. Pass the module's other outputs through unchanged.
- **Check the hook:** with the edit at block ℓ, the pooled `conformer_ℓ` feature must move by exactly
  the edit, and the pooled outputs of earlier blocks must not change.
- **Readout:** the 16K head on all 26 edited pooled layers. Also measure, at each later layer, how
  much of the edit remains: the projection onto that layer's own dialect direction.
- **Arms:** edit at ℓ ∈ {L\* − 4, L\*, L\* + 4}, and at every block at once (as in Arditi). Controls:
  a random direction with the same norm, and the direction of a different dialect.
- **Questions:** does removing a dialect direction at block ℓ still remove it after blocks ℓ+1…24
  (does the encoder rebuild it)? Does adding μ_B − μ_A at a middle block move the head's predictions
  to B? Does it take a smaller α than at the input (the encoder amplifies it) or a larger one (it
  damps it)?

The cost is one forward pass per clip and arm, about 1,000 clips × ~10 arms. The run can be split
by arm across sessions.

## Phase 3: a controlled recording test

ADI-20 has no speaker labels and no parallel text. A direction could still mix dialect with speaker
or channel. The controlled test records the same sentences in different dialects (MADAR sentences
read by volunteers, or the Almeman et al. 2013 parallel corpus if it is obtainable). Several
speakers per dialect are needed, ideally bidialectal speakers who record both. Project those
recordings on the Phase 1 directions:

- the same speaker in two dialects should move along the dialect direction;
- different speakers in one dialect should not;
- a speaker-only null (two takes by one speaker in one dialect) sets the noise floor.

## Related work: the same idea in text models

Searched 2026-11-29. Several text papers build dialect or language directions with this recipe. The
closest is Elozeiri et al. (2026), which steers Arabic dialects in text LLMs. The search found no
dialect or accent *direction* work on self-supervised speech encoders, only layer-wise accent
probing. That gap is this study's place. The search was not exhaustive.

| Paper | What they did | What it tells us | Part |
| --- | --- | --- | --- |
| Elozeiri, Abassy, Kallas, Dalvi, Nakov, Inui, Durrani 2026, *Can Dialects Be Steered Like Languages?* (Findings of EMNLP 2026; arXiv 2607.03936) | ALLaM-7B and Fanar-9B. Direction = mean over **all response tokens** of dialect minus MSA, on MADAR parallel pairs (Cairo, Rabat, Beirut, Doha, Riyadh, Aleppo). Added to one residual layer during generation | Same difference of means. Their token average plays the role of our time average. Best layers sit in the middle to upper middle (ALLaM 11–20 of 32, Fanar 19–24 of 42). Directions stabilize by about 4k examples. PCA shows geographically coherent clusters. Vector steering beats sparse neurons, which cover under 1% of MLP units but only 5–21% of the direction. An explicit dialect prompt still beat vector steering on ALLaM. High α hurt fluency (Fanar MOR). They did not test removing the direction | 1, 2, 4 |
| Sallouh, Popovič, Färber 2026, *Does MSA Dominate Arabic Dialects in LLMs?* (arXiv 2610.11510) | BLOOM, mGPT, Qwen2.5, Llama-3.1, ArabianGPT on 26 MADAR varieties. GMM/NMI separability per layer, probes | In text, dialects are dense and entangled (NMI about 0.1–0.2), but confusions follow geography (Rabat–Fes, Tunis–Sfax). The best layer depends on the model. They warn that few writers per dialect can inflate separability, the text version of our speaker confound | 1, 2, 5 |
| Elshabrawy et al. 2025, *When Alignment Hurts* (arXiv 2508.12803) | MSA subspace = SVD of a probe's weights (MSA vs dialects). Training-time penalty on the projection onto it | Pushing dialect states out of the MSA subspace improved dialect generation (+2.0 chrF++ on average, +4.9 for Cairo) and hurt MSA. Evidence that an MSA direction is causally relevant in text | 3 |
| Chang, Tu, Bergen 2022, *The Geometry of Multilingual Language Model Representations* (EMNLP 2022) | XLM-R language means, subspaces, LDA language axes | Adding μ_B − μ_A to language A raised target-language predictions from 10% to 47%. That is exactly our steering formula. Language axes are stable in middle layers, and related languages cluster | 2, 4 |
| Srivastav 2026, *Steering the Language Axis* (arXiv 2608.12334) | Qwen and Llama language axis; steering and ablation per layer | Compares steering with a **norm-matched random direction** (0.994 vs 0.027 target-language ratio). Ablation works only at some layers | 3, 4 |
| Wu et al. 2026, *LLMs Silently Correct African American English* (arXiv 2607.06845) | AAE − SAE difference of means at the last context token, layers chosen by causal tracing, steering spread over 4 layers | Spreading the edit over several layers beat a single layer, the analogue of the 16K head reading a mix of layers | 4 |
| Libovický et al. 2020; Xie et al. 2022 (LSAR, EMNLP 2022); Fan et al. 2025, *The Medium Is Not the Message* (EMNLP 2025) | Remove language means, a low-rank language subspace, or LEACE-erase language identity in multilingual embeddings | Removing the language component improves cross-lingual retrieval. This is the precedent for Part 3's removal, and for removing a corpus direction later | 3 |
| Abdelali, Durrani, Dalvi, Sajjad 2022, *Post-hoc analysis of Arabic transformer models* (BlackboxNLP 2022); Khalak et al. 2026, *From FusHa to Folk* (VarDial 2026) | Layer probing of Arabic BERT models for dialect ID; transfer between dialects | MSA-trained models miss dialect nuances. Transfer between dialects partly follows geography | 1, 2 |

Checks this suggests adding to our parts:

- **Part 1:** a sample-size curve, re-estimating the directions from 25, 50 and 100 clips per dialect and reporting their cosine with the full estimate (Elozeiri et al., App. B.4).
- **Part 2:** directions relative to MSA (μ_d − μ_MSA) beside the one-vs-rest directions, because the text work measures dialects against MSA.
- **Part 3:** a sparse-vs-distributed test, removing or keeping only the top-k dimensions of each direction against random sets of the same size (the neuron coverage control of Elozeiri et al.).
- **Part 4:** a norm-matched random-direction control for every steering curve (Srivastav).
- **Paper framing:** text LLMs show entangled, MSA-dominated dialect spaces. Whether speech features separate dialects more cleanly is a comparison Part 1's numbers can answer.

## Caveats

- **Corpus and length confound.** BAH, TUN and MSA come from other corpora than ADI-17. BAH clips
  have a median of about 28 s (MSA dev about 18 s) against about 6 s for the other dialects. Their
  directions may partly encode corpus or length. E5 tests this; state the result either way.
- **Speakers unknown.** Fit/dev separation is by clip and audio hash, not by speaker.
- **Small fit set.** 100 clips per dialect is enough to start. Final figures should use the 16K
  fit set.
- **Attention pooling is out.** Centroids of attention-pooled features would be circular (the
  attention is trained on dialect labels), so mean pooling is used throughout.
- **Do not pick models from these results.** The analysis explains the representation; model
  choice stays with the full-data runs ([future_experiments.md](future_experiments.md)).

## References

- A. Arditi et al. *Refusal in Language Models Is Mediated by a Single Direction.* NeurIPS 2024.
- N. Belrose et al. *LEACE: Perfect linear concept erasure in closed form.* NeurIPS 2023.
- S. Ravfogel et al. *Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection.* ACL 2020.
- S. Marks and M. Tegmark. *The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets.* 2023 (mass-mean probes vs logistic probes).
- M. H. Karnib. *Reading a refusal direction in Arabic.* Experiment notes, May 2026. https://mohamadkarnib.com/arabic-safety
- K. Elozeiri, M. Abassy, O. Kallas, F. Dalvi, P. Nakov, K. Inui, N. Durrani. *Can Dialects Be Steered Like Languages? Sparse Neurons and Distributed Directions in Arabic LLMs.* Findings of EMNLP 2026. https://arxiv.org/abs/2607.03936, code https://github.com/mbzuai-nlp/arabic-dialect-steering
- A. Sallouh, N. Popovič, M. Färber. *Does Modern Standard Arabic (MSA) Dominate Arabic Dialects in LLMs? A Representation-Level Analysis.* arXiv 2610.11510, 2026.
- A. Elshabrawy et al. *When Alignment Hurts: Decoupling Representational Spaces in Multilingual Models.* arXiv 2508.12803, 2025.
- T. A. Chang, Z. Tu, B. K. Bergen. *The Geometry of Multilingual Language Model Representations.* EMNLP 2022.
- A. Srivastav. *Steering the Language Axis: From Linear Decodability to Causal Control.* arXiv 2608.12334, 2026.
- H. Wu et al. *LLMs Silently Correct African American English: Auditing and Mitigating Dialect Bias via Activation Steering.* arXiv 2607.06845, 2026.
- J. Libovický, R. Rosa, A. Fraser. *On the Language Neutrality of Pre-trained Multilingual Representations.* Findings of EMNLP 2020.
- Z. Xie, H. Zhao, T. Yu, S. Li. *Discovering Low-rank Subspaces for Language-agnostic Multilingual Representations.* EMNLP 2022.
- Y. Fan, Y. Tian, S. Ravfogel, M. Sachan, E. Ash, A. Hoyle. *The Medium Is Not the Message: Deconfounding Document Embeddings via Linear Concept Erasure.* EMNLP 2025. https://arxiv.org/abs/2507.01234
- A. Abdelali, N. Durrani, F. Dalvi, H. Sajjad. *Post-hoc analysis of Arabic transformer models.* BlackboxNLP 2022.
- A. Khalak, A. Issam, G. Spanakis. *From FusHa to Folk: Exploring Cross-Lingual Transfer in Arabic Language Models.* VarDial 2026.

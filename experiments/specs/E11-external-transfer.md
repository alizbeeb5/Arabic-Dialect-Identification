# E11 transfer to a second external corpus

**Owner** Ali Zbeeb  
**Status** Draft for MadryLab Batch 1  
**Primary budget** 1,000 labeled ADI-20 clips

## Question and comparison

Does full VIB improve transfer on a second speech corpus? Evaluate the five frozen Layer 20 checkpoint pairs from [E11 replication](E11-replication.md), seeds `493–497`. The primary comparison is full VIB (`beta = 0.01`) against the matched stochastic `beta = 0` head. Compare mean-only with the same baseline as a secondary analysis. Use each checkpoint's saved input standardizer and posterior-mean inference. Freeze the checkpoints, labels, and cohort before scoring. Model selection uses full ADI-20 validation. Keep Casablanca test sealed.

## Audit the cohort before scoring

Start with [ARCADE-full](https://huggingface.co/datasets/riotu-lab/ARCADE-full) at revision `9bc8458288eb8290b9c676e3b1065803970581a0`. ARCADE is radio speech annotated at city level. Map verified dialectal speech to ADI-20 country labels by an explicit lookup table. The metadata gives the origin of the recording, so review whether the speech supports the proposed dialect label. See the [ARCADE paper](https://arxiv.org/abs/2601.02209).

- Consolidate annotations by city and filename. Start with clips marked suitable for dialect modeling and containing a single speaker. Exclude MSA, mixed speech, music, and disputed or uncertain labels unless resolved by review. Resolve disagreements using two Arabic-speaking reviewers who have no model outputs. Record decisions and exclusions.
- Group clips by the original broadcast or recording where identifiable. Join against ADI-20 training and development and the project's existing Casablanca development manifests by available source, recording and speaker identifiers, encoded-audio hash, and hash of normalized decoded audio. Review plausible near-duplicates and overlapping segments. Exclude confirmed overlaps and unresolved high-confidence matches. Report missing metadata and unknown AraBEST pretraining overlap.
- Proposed eligibility floor for a headline result is four mapped dialects with at least 50 usable clips and five identifiable recording groups per dialect after screening. Apply this rule before scoring and keep every qualifying dialect. Publish an audit and report insufficient support if the cohort fails. SHAMS contains Casablanca-derived rows and source–dialect confounding. Evaluate any vetted LangMedia-only slice separately as a Levantine diagnostic. [SHAMS dataset card](https://huggingface.co/datasets/shams-nlp/shams)

## Metrics and decision rule

Predict with the unrestricted 20-way head. Compute macro-F1 over eligible reference dialects and count predictions outside the eligible labels as errors. Report corpus and per-dialect support, accuracy, coverage, per-dialect precision and recall, and the five paired differences. The primary outcome is mean full-VIB minus baseline macro-F1. Report a paired 95% stratified clip-bootstrap interval using common resamples over clips for every arm and seed, and a recording-group bootstrap sensitivity check.

Call the direction supported on this cohort if the lower interval endpoint exceeds zero. Apply the replication's 2-percentage-point observed-gain threshold for practical relevance. If ARCADE qualifies, also report the checkpoint contrast on both corpora restricted to their shared reference dialects, if at least two shared dialects qualify. Keep the unrestricted prediction space for both and identify the reference labels and cohort in every result.

## Entry point, compute, and outputs

Start the audit from the pinned snapshot:

```bash
hf download riotu-lab/ARCADE-full --repo-type dataset \
  --revision 9bc8458288eb8290b9c676e3b1065803970581a0 \
  --local-dir inputs/ARCADE-full
```

The new-corpus scoring adapter and its cluster command are pending the audit. Reuse the [Layer 20 replication notebook](../../notebooks/research/ADI20_E11_Layer20_KL_Controls_Kaggle.ipynb) for feature preprocessing, the checkpoint format, and paired scoring. The audit uses CPU and reviewer time. GPU work consists of one encoder pass over eligible clips and inference with saved heads. Time 100 retained clips before extrapolating extraction GPU-hours and peak memory.

Save eligibility and exclusion tables, the label map, metadata and overlap coverage, a hashed manifest with recording groups, checkpoint hashes and revisions, per-clip predictions, the metrics and intervals, and resource use under `results/E11-external-transfer/`.

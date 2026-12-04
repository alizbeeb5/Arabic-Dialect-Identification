# Replay of CodaBench submission 1078006

The final ensemble takes four sets of scores for the same recordings. It combines the earlier speech-and-transcript ensemble (60%), an external word/character classifier (20%), multi-query MARBERTv2 (10%) and Jais 3 32B (10%). The supplied selection file stores each component’s temperature and all 20 country offsets. The scoring step renormalizes the weights over the components available for each clip. On the official blind set the ensemble classified 436 of 878 clips correctly (49.66%). [Official result](https://www.codabench.org/competitions/17168/detailed_results/1078006/)

## Inputs

The CLI requires Python 3.10 or newer and NumPy. Provide one unique clip ID per line in the desired output order. Each component must supply an NPZ with `ids`, `logits`, `available` and `classes`. The score matrix has one row per clip and 20 columns. The Boolean availability mask marks clips with usable evidence from that component. Every archive must contain the complete inventory of clip IDs. Rows can be in any order. Indices start at zero and follow this class order.

```text
MSA BAH TUN ALG EGY IRA JOR KSA KUW LEB LIB MAU MOR OMA PAL QAT SUD SYR UAE YEM
```

## Official replay

The included example contains the four score archives, ordered IDs, compact calibration record and original submitted ZIP. This command reproduced all 878 predictions from 17,560 component-fused scores. The maximum absolute difference between the locally computed and submitted scores was 8.89 × 10⁻¹⁶.

```bash
python fuse_scores.py --selection example/recipe.json --ids example/blind-ids.txt \
  --incumbent example/incumbent.npz --lexical example/lexical.npz \
  --external example/external.npz --jais32 example/jais32.npz \
  --verify-official example/official-submission.zip --output replay.zip
```

## Original project files

Set `project` to the project root. Supply the path to this script where required. Run from a folder where you can write the replay output.

```bash
scale="$project/training/benchmark-scale"
python fuse_scores.py \
  --selection "$scale/final/selection.json" \
  --ids "$project/training/evaluation/final-models/primary/packaged/blind-ids.txt" \
  --incumbent "$scale/incumbent/blind.npz" \
  --lexical "$scale/lexical/scores/blind.npz" \
  --external "$scale/external/predictions/blind.npz" \
  --jais32 "$scale/jais32/scores/blind.npz" \
  --verify-official "$scale/final/submission.zip" \
  --output replay.zip
```

The reference check verifies the original ZIP’s SHA-256, compares all 17,560 scores at a floating-point tolerance of 1e-12, and checks all 878 class decisions. The output ZIP contains `logits.tsv` and `predictions.tsv`.

For new audio, first run the four component pipelines to produce the per-clip scores. Use the same frozen selection file and an ID list for the new clips. Omit `--verify-official` for those inputs.

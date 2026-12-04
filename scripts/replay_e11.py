"""Verify the published E11 contrasts and replay the fresh runs from integer counts."""

import csv
import json
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, stdev

RESULTS = Path(__file__).resolve().parents[1] / "results"
CASABLANCA = "Casablanca_full6819"
ADI20 = "ADI20_dev_full"
REPLICATION = RESULTS / "E11-replication/replication_20261129-145442-581922"
FACTORIAL = RESULTS / "E11-mean-noise/replication_20261129-145640-462722"


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check(actual, recorded, label):
    if not isclose(actual, float(recorded), rel_tol=0, abs_tol=1e-8):
        raise ValueError(f"{label}: replay produced {actual}, archive records {recorded}")


def replay_historical():
    archive = RESULTS / "e11-vib"
    metrics = {
        (row["train_n"], row["split"], row["seed"], row["arm"]): row
        for row in rows(archive / "metrics_per_seed.csv")
    }
    grouped = defaultdict(list)
    for row in rows(archive / "paired_deltas_per_seed.csv"):
        budget, split, seed, control = (
            row["train_n"], row["split"], row["seed"], row["control"]
        )
        vib = metrics[budget, split, seed, f"{budget}_vib_d128_b0.01"]
        baseline = metrics[budget, split, seed, f"{budget}_{control}"]
        for field in ("train_ids_sha256", "eval_ids_sha256", "updates"):
            if vib[field] != baseline[field]:
                raise ValueError(f"Historical pair has different {field}: {budget}/{split}/{seed}/{control}")
        delta = 100 * (float(vib["macro_f1"]) - float(baseline["macro_f1"]))
        check(delta, row["delta_pp"], f"historical {budget}/{split}/{seed}/{control}")
        grouped[budget, split, control].append(delta)
    for row in rows(archive / "paired_deltas_summary.csv"):
        budget, split, control = row["train_n"], row["split"], row["control"]
        values = grouped[budget, split, control]
        check(len(values), row["seeds"], "historical seed count")
        check(mean(values), row["mean_pp"], "historical mean")
        check(stdev(values), row["sd_pp"], "historical paired SD")
        if split == CASABLANCA and control == "vib_d128_b0":
            print(f"Historical {budget} labels, VIB gain: {mean(values):+.2f} pp")


def matrix_metrics(path, split):
    with path.open(newline="", encoding="utf-8") as stream:
        header, *records = csv.reader(stream)
    labels = header[1:-1]
    if header[-1] != "FAILED" or [row[0] for row in records] != [*labels, "FAILED"]:
        raise ValueError(f"Unexpected confusion-matrix labels in {path}")
    counts = [list(map(int, row[1:])) for row in records]
    if any(len(row) != len(labels) + 1 or min(row) < 0 for row in counts) or any(counts[-1]):
        raise ValueError(f"Invalid counts in {path}")

    support = list(map(sum, counts))
    predicted = list(map(sum, zip(*counts)))
    total = sum(support)
    supported = [i for i in range(len(labels)) if support[i]]
    failed = predicted[-1]
    expected = {CASABLANCA: (6819, 8, 1), ADI20: (10806, 20, 0)}[split]
    if (total, len(supported), failed) != expected:
        raise ValueError(f"Unexpected cohort counts in {path}")
    accuracy = sum(counts[i][i] for i in supported) / total
    macro_f1 = mean(2 * counts[i][i] / (support[i] + predicted[i]) for i in supported)
    return {"accuracy": accuracy, "macro_f1": macro_f1, "coverage": (total - failed) / total}


def replay_matrices(archive):
    scores = {}
    for row in rows(archive / "metrics_per_seed.csv"):
        budget, split, seed, arm = row["budget"], row["split"], row["seed"], row["arm"]
        path = archive / budget / "confusion" / f"{arm}_seed{seed}_{split}.csv"
        computed = matrix_metrics(path, split)
        for metric, value in computed.items():
            check(value, row[metric], f"{path.name} {metric}")
        key = (budget, split, seed, arm)
        if key in scores:
            raise ValueError(f"Duplicate run {key}")
        scores[key] = computed["macro_f1"]
    print(f"{archive.parent.name}: replayed {len(scores)} confusion matrices")
    return scores


def replay_contrasts(archive, scores, contrasts):
    grouped = defaultdict(list)
    for row in rows(archive / "paired_contrasts.csv"):
        budget, contrast, seed = row["budget"], row["contrast"], row["seed"]
        value = 100 * sum(
            weight * scores[budget, CASABLANCA, seed, arm]
            for weight, arm in contrasts[contrast]
        )
        check(value, row["difference_pp"], f"{contrast}/{seed}")
        grouped[budget, contrast].append(value)
    for row in rows(archive / "contrast_summary.csv"):
        values = grouped[row["budget"], row["contrast"]]
        check(len(values), 5, f'{row["contrast"]} draw count')
        check(mean(values), row["mean_pp"], f'{row["contrast"]} mean')
        if row["contrast"] in ("vib_minus_beta0", "deterministic_mean_penalty", "shared_on_minus_vib"):
            print(f'{row["contrast"]}: {mean(values):+.2f} pp ({sum(v > 0 for v in values)}/5 positive)')


def main():
    replay_historical()
    replication_scores = replay_matrices(REPLICATION)
    factorial_scores = replay_matrices(FACTORIAL)

    source_means = {
        arm: mean(replication_scores["1000", ADI20, str(seed), arm] for seed in range(493, 498))
        for arm in ("beta0", "decay_0.001", "decay_0.1")
    }
    selected = max(source_means, key=source_means.get)
    selection = json.loads((REPLICATION / "1000/source_selection.json").read_text(encoding="utf-8"))
    if selected != selection["decay_arm"]:
        raise ValueError("Source-only weight-decay selection differs from the archive")
    replay_contrasts(REPLICATION, replication_scores, {
        "vib_minus_beta0": [(1, "vib"), (-1, "beta0")],
        "vib_minus_mean_only": [(1, "vib"), (-1, "mean_only")],
        "mean_only_minus_beta0": [(1, "mean_only"), (-1, "beta0")],
        "vib_minus_tuned_decay": [(1, "vib"), (-1, selected)],
    })

    deterministic = [(1, "deterministic_on"), (-1, "deterministic_off")]
    contrasts = {"deterministic_mean_penalty": deterministic}
    for noise in ("fixed", "shared"):
        penalty = [(1, f"{noise}_on"), (-1, f"{noise}_off")]
        contrasts[f"{noise}_mean_penalty"] = penalty
        contrasts[f"{noise}_penalty_interaction"] = penalty + [(-weight, arm) for weight, arm in deterministic]
        contrasts[f"{noise}_noise_only"] = [(1, f"{noise}_off"), (-1, "deterministic_off")]
    for noise in ("deterministic", "fixed", "shared"):
        for state in ("on", "off"):
            arm = f"{noise}_{state}"
            for reference in ("beta0", "vib"):
                contrasts[f"{arm}_minus_{reference}"] = [(1, arm), (-1, reference)]
    replay_contrasts(FACTORIAL, replication_scores | factorial_scores, contrasts)


if __name__ == "__main__":
    main()

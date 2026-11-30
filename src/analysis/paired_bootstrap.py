#!/usr/bin/env python3
"""E11-FT scoring, paired bootstrap and decision table (experiments/specs/E11-FT.md, section 6).

Macro-F1 and the bootstrap follow E11-replication's `score_arms`: failures are an extra
predicted class, F1 averages the reference labels only, and clips are resampled within each
reference label with one shared resample for every arm and seed (2,000 rounds, seed 117).

    python -m src.analysis.paired_bootstrap --runs "$RUNS_ROOT" --out results/E11-FT
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/finetune_kl/E11-FT.json"
LABELS_PATH = ROOT / "configs/labels.json"
FAILED = -1
MAIN_ARMS = ("FRZ-0", "FRZ-KL", "FT-0", "FT-KL")
REFERENCE_ARMS = ("REF-L20-0", "REF-L20-KL")
CONTRASTS = {
    "primary_ft_kl_gain": (("FT-KL", 1), ("FT-0", -1)),
    "gate_frozen_kl_gain": (("FRZ-KL", 1), ("FRZ-0", -1)),
    "interaction_ft_minus_frozen_gain": (("FT-KL", 1), ("FT-0", -1), ("FRZ-KL", -1), ("FRZ-0", 1)),
    "finetune_effect_beta0": (("FT-0", 1), ("FRZ-0", -1)),
    "finetune_effect_kl": (("FT-KL", 1), ("FRZ-KL", -1)),
    "reference_kl_gain": (("REF-L20-KL", 1), ("REF-L20-0", -1)),
    "frozen_minus_reference_beta0": (("FRZ-0", 1), ("REF-L20-0", -1)),
    "frozen_minus_reference_kl": (("FRZ-KL", 1), ("REF-L20-KL", -1)),
}


# ---------------------------------------------------------------- scoring

def load_labels(path=LABELS_PATH):
    return json.loads(Path(path).read_text())["label_order"]


def reference_ids(spec, labels):
    """`"all"` or a list of label names -> sorted label indices."""
    names = labels if spec == "all" else spec
    unknown = [n for n in names if n not in labels]
    if unknown:
        raise ValueError(f"Unknown reference labels: {unknown}")
    return sorted(labels.index(n) for n in names)


def encode(truth, pred, n_labels):
    """Pair codes for a confusion count; failures (-1) become class n_labels."""
    n_classes = n_labels + 1
    pred = np.where(np.asarray(pred) < 0, n_classes - 1, pred)
    return n_classes * np.asarray(truth) + pred


def macro_f1_codes(coded, indexes, n_labels, refs):
    n_classes = n_labels + 1
    counts = np.bincount(coded[indexes], minlength=n_classes ** 2).reshape(n_classes, n_classes)
    support = counts.sum(axis=0)[refs] + counts.sum(axis=1)[refs]
    hits = 2 * counts.diagonal()[refs]
    return np.divide(hits, support, out=np.zeros_like(support, dtype=float), where=support > 0).mean()


def score(truth, pred, labels, refs):
    """Accuracy, coverage, macro-F1 over refs, per-label metrics and the confusion matrix."""
    truth, pred = np.asarray(truth), np.asarray(pred)
    n = len(labels)
    coded = encode(truth, pred, n)
    counts = np.bincount(coded, minlength=(n + 1) ** 2).reshape(n + 1, n + 1)
    per_label = []
    for r in refs:
        tp, predicted, actual = counts[r, r], counts[:, r].sum(), counts[r, :].sum()
        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0
        per_label.append({"label": labels[r], "support": int(actual), "precision": float(precision),
                          "recall": float(recall),
                          "f1": float(2 * tp / (predicted + actual)) if predicted + actual else 0.0})
    return {"n": int(len(truth)), "scored": int((pred >= 0).sum()),
            "coverage": float((pred >= 0).mean()) if len(pred) else 0.0,
            "accuracy": float((pred == truth).mean()) if len(pred) else 0.0,
            "macro_f1": float(macro_f1_codes(coded, slice(None), n, refs)),
            "reference_labels": [labels[r] for r in refs], "per_label": per_label,
            "confusion": counts.tolist(), "confusion_labels": [*labels, "FAILED"]}


def stratified_bootstrap(truth, predictions, n_labels, refs, rounds, seed):
    """Point macro-F1 and bootstrap samples per key; one resample serves every key."""
    truth = np.asarray(truth)
    coded = {key: encode(truth, value, n_labels) for key, value in predictions.items()}
    points = {key: macro_f1_codes(value, slice(None), n_labels, refs) for key, value in coded.items()}
    samples = {key: np.empty(rounds) for key in coded}
    strata = [np.flatnonzero(truth == label) for label in refs]
    rng = np.random.default_rng(seed)
    for i in range(rounds):
        ids = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in strata])
        for key, value in coded.items():
            samples[key][i] = macro_f1_codes(value, ids, n_labels, refs)
    return points, samples


def contrast(points, samples, seeds, terms, seed_rng):
    """Seed-mean paired difference in pp, clip CI, and a clip-plus-seed resampling CI."""
    values = np.array([100 * sum(sign * points[arm, s] for arm, sign in terms) for s in seeds])
    per_seed = np.stack([100 * sum(sign * samples[arm, s] for arm, sign in terms) for s in seeds])
    low, high = np.quantile(per_seed.mean(axis=0), (0.025, 0.975))
    picks = seed_rng.integers(0, len(seeds), size=(per_seed.shape[1], len(seeds)))
    resampled = per_seed[picks, np.arange(per_seed.shape[1])[:, None]].mean(axis=1)
    s_low, s_high = np.quantile(resampled, (0.025, 0.975))
    return {"per_seed_pp": dict(zip(map(int, seeds), values.tolist())),
            "mean_pp": float(values.mean()), "sd_pp": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "ci_low_pp": float(low), "ci_high_pp": float(high),
            "seed_resampled_ci_low_pp": float(s_low), "seed_resampled_ci_high_pp": float(s_high),
            "positive_seeds": int((values > 0).sum()), "n_seeds": len(seeds)}


def decide(primary, gate, dev_cost, settings, extension_available):
    """Section 6 rule. Returns the decision name and the checks behind it."""
    threshold = settings["practical_threshold_pp"]
    checks = {
        "gate_lower_bound_above_zero": gate["ci_low_pp"] > 0,
        "primary_lower_bound_above_zero": primary["ci_low_pp"] > 0,
        "primary_mean_at_least_threshold": primary["mean_pp"] >= threshold,
        "primary_positive_seed_fraction": primary["positive_seeds"]
        >= math.ceil(settings["positive_seed_fraction"] * primary["n_seeds"] - 1e-9),
        "dev_cost_within_floor": dev_cost["ci_low_pp"] >= settings["dev_cost_floor_pp"],
        "primary_upper_bound_below_threshold": primary["ci_high_pp"] < threshold,
    }
    if not checks["gate_lower_bound_above_zero"]:
        decision = "gate_failed_stop"
    elif all(checks[k] for k in ("primary_lower_bound_above_zero", "primary_mean_at_least_threshold",
                                  "primary_positive_seed_fraction", "dev_cost_within_floor")):
        decision = "keep_kl"
    elif checks["primary_upper_bound_below_threshold"] or not checks["dev_cost_within_floor"]:
        decision = "drop_kl"
    else:
        decision = "inconclusive_run_extension" if extension_available else "inconclusive_drop_kl"
    return decision, checks


# ---------------------------------------------------------------- run loading

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_runs(runs_root, stages, labels):
    """{(arm, seed): {set: (clip_ids, predicted index array)}} for completed runs."""
    found = {}
    for stage in stages:
        for record_path in sorted((Path(runs_root) / stage).glob("*/run_record.json")):
            record = json.loads(record_path.read_text())
            if record.get("status") != "completed":
                continue
            key = (record["arm"], int(record["seed"]))
            if key in found:
                raise ValueError(f"Two completed runs for {key}")
            sets = {}
            for path in sorted(record_path.parent.glob("predictions_*.jsonl")):
                rows = read_jsonl(path)
                pred = np.array([labels.index(r["predicted_label"]) if r["status"] == "ok" else FAILED
                                 for r in rows])
                sets[path.stem.removeprefix("predictions_")] = ([r["clip_id"] for r in rows], pred)
            found[key] = sets
    return found


def load_replication(path, seeds, clip_ids, labels):
    """E11-replication predictions: <run>/1000/predictions/<arm>_seed<seed>_Casablanca_full6819.csv.gz."""
    names = {"REF-L20-0": "beta0", "REF-L20-KL": "vib"}
    out = {}
    for arm, name in names.items():
        for seed in seeds:
            file = Path(path) / "1000" / "predictions" / f"{name}_seed{seed}_Casablanca_full6819.csv.gz"
            if not file.exists():
                continue
            with gzip.open(file, "rt", newline="") as stream:
                rows = list(csv.DictReader(stream))
            if [r["clip_id"] for r in rows] != clip_ids:
                raise ValueError(f"Clip order differs in {file}")
            out[arm, seed] = np.array([FAILED if r["prediction"] == "FAILED" else labels.index(r["prediction"])
                                       for r in rows])
    return out


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- main

def analyze(runs_root, config, out, rounds=None, seed=None, replication_run=None):
    labels = load_labels()
    settings = config["analysis"]
    rounds = rounds or settings["bootstrap_rounds"]
    seed = settings["bootstrap_seed"] if seed is None else seed
    runs = load_runs(runs_root, ("report", "extend"), labels)
    report_seeds = config["seeds"]["report"] + config["seeds"]["extension"]
    seeds = [s for s in report_seeds if all((arm, s) in runs for arm in MAIN_ARMS)]
    if not seeds:
        raise ValueError("No seed has all four completed arms (FRZ-0, FRZ-KL, FT-0, FT-KL)")
    missing = [s for s in config["seeds"]["report"] if s not in seeds]
    if missing:
        raise ValueError(f"Reporting seeds without all four completed arms: {missing}")
    arms = list(MAIN_ARMS) + [a for a in REFERENCE_ARMS if all((a, s) in runs for s in seeds)]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifests = {name: read_jsonl(ROOT / spec["manifest"]) for name, spec in config["data"]["eval_sets"].items()}

    metrics_rows, dialect_rows, delta_rows, summary_rows, result = [], [], [], [], {}
    for set_name, rows in manifests.items():
        clip_ids = [r["clip_id"] for r in rows]
        truth = np.array([labels.index(r["label"]) for r in rows])
        refs = reference_ids(config["data"]["eval_sets"][set_name]["reference_labels"], labels)
        predictions = {}
        for arm in arms:
            for s in seeds:
                ids, pred = runs[arm, s].get(set_name, (None, None))
                if ids is None:
                    raise ValueError(f"{arm} seed {s} has no {set_name} predictions")
                if ids != clip_ids:
                    raise ValueError(f"{arm} seed {s}: {set_name} clip order differs from the manifest")
                predictions[arm, s] = pred
                scored = score(truth, pred, labels, refs)
                metrics_rows.append({"set": set_name, "arm": arm, "seed": s,
                                     **{k: scored[k] for k in ("n", "scored", "coverage", "accuracy", "macro_f1")}})
                dialect_rows += [{"set": set_name, "arm": arm, "seed": s, **row} for row in scored["per_label"]]
        points, samples = stratified_bootstrap(truth, predictions, len(labels), refs, rounds, seed)
        seed_rng = np.random.default_rng(seed + 1)
        result[set_name] = {}
        for name, terms in CONTRASTS.items():
            if any(arm not in arms for arm, _ in terms):
                continue
            summary = contrast(points, samples, seeds, terms, seed_rng)
            result[set_name][name] = summary
            delta_rows += [{"set": set_name, "contrast": name, "seed": s, "difference_pp": v}
                           for s, v in summary["per_seed_pp"].items()]
            summary_rows.append({"set": set_name, "contrast": name,
                                 **{k: v for k, v in summary.items() if k != "per_seed_pp"}})
        if replication_run and set_name == "casablanca_validation":
            theirs = load_replication(replication_run, seeds, clip_ids, labels)
            comparison = [{"arm": arm, "seed": s, "agreement": float((pred == predictions[arm, s]).mean()),
                           "ours_macro_f1": score(truth, predictions[arm, s], labels, refs)["macro_f1"],
                           "replication_macro_f1": score(truth, pred, labels, refs)["macro_f1"]}
                          for (arm, s), pred in theirs.items() if (arm, s) in predictions]
            write_csv(out / "reference_vs_replication.csv", comparison)

    primary_set = settings["primary_set"]
    primary = result[primary_set]["primary_ft_kl_gain"]
    gate = result[primary_set]["gate_frozen_kl_gain"]
    dev_cost = result["dev"]["primary_ft_kl_gain"]
    extension_available = len(seeds) < len(report_seeds)
    decision, checks = decide(primary, gate, dev_cost, settings, extension_available)
    write_csv(out / "metrics_per_seed.csv", metrics_rows)
    write_csv(out / "per_dialect_metrics.csv", dialect_rows)
    write_csv(out / "paired_deltas.csv", delta_rows)
    write_csv(out / "contrast_summary.csv", summary_rows)
    payload = {"decision": decision, "checks": checks, "seeds": seeds, "arms": arms,
               "bootstrap": {"rounds": rounds, "seed": seed, "stratified_by": "reference label",
                             "seed_resampling_rng": seed + 1},
               "settings": settings, "contrasts": result}
    (out / "decision.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out / "summary.md").write_text(summary_markdown(metrics_rows, result, decision, seeds, primary_set))
    return payload


def summary_markdown(metrics_rows, result, decision, seeds, primary_set):
    mean = {}
    for row in metrics_rows:
        mean.setdefault((row["set"], row["arm"]), []).append(row["macro_f1"])
    cell = lambda s, a: f"{np.mean(mean[s, a]):.4f}" if (s, a) in mean else "n/a"
    p, g = result[primary_set]["primary_ft_kl_gain"], result[primary_set]["gate_frozen_kl_gain"]
    fmt = lambda c: f"{c['mean_pp']:+.2f} pp [{c['ci_low_pp']:+.2f}, {c['ci_high_pp']:+.2f}]"
    return "\n".join([
        "# E11-FT result", "",
        f"Seeds: {', '.join(map(str, seeds))}. Decision: **{decision}**.", "",
        f"| {primary_set} macro-F1 | β = 0 | β = 0.01 | KL gain, mean [95% CI] |",
        "| --- | ---: | ---: | ---: |",
        f"| Frozen | {cell(primary_set, 'FRZ-0')} | {cell(primary_set, 'FRZ-KL')} | {fmt(g)} |",
        f"| Fine-tuned | {cell(primary_set, 'FT-0')} | {cell(primary_set, 'FT-KL')} | {fmt(p)} |", "",
        f"ADI-20 dev cost of KL with fine-tuning: {fmt(result['dev']['primary_ft_kl_gain'])}.", ""])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, required=True, help="RUNS_ROOT with report/ and extend/ runs")
    parser.add_argument("--out", type=Path, default=ROOT / "results/E11-FT")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--replication-run", type=Path, help="E11-replication output folder (optional cross-check)")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    payload = analyze(args.runs, config, args.out, args.rounds, args.seed, args.replication_run)
    print(f"Decision: {payload['decision']} (seeds {payload['seeds']}); wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

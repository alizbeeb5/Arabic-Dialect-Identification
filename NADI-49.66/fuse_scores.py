import argparse
import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np

CLASSES = "MSA BAH TUN ALG EGY IRA JOR KSA KUW LEB LIB MAU MOR OMA PAL QAT SUD SYR UAE YEM".split()
SHARES = {"incumbent": 0.6, "lexical": 0.1, "external": 0.2, "jais32": 0.1}
OFFICIAL_SHA256 = "7d1675cdf478449640f17a57da7375bcd6809e543305171dad0a38e8154809dd"
SELECTION_SHA256 = "c7636dfb6dd07415e05db0ae20cc0264c29f4cd6a1c5a10a7ac5b50069b23738"
COMPACT_SELECTION_SHA256 = "dbb56a1b64660608e5c1dbdefebcb4afd03e523544d40bc4074a475aafef5950"


def load_family(path, ids):
    with np.load(path, allow_pickle=False) as data:
        source_ids = data["ids"].tolist()
        logits = data["logits"].astype(np.float64)
        available = data["available"]
        if data["classes"].tolist() != CLASSES or logits.shape != (len(ids), len(CLASSES)):
            raise ValueError(f"Class ordering or score matrix shape differs in {path}")
        if len(source_ids) != len(ids) or set(source_ids) != set(ids):
            raise ValueError(f"Clip IDs differ in {path}")
        if available.dtype != np.dtype(bool) or available.shape != (len(ids),) or not np.isfinite(logits).all():
            raise ValueError(f"Invalid scores or availability mask in {path}")
    positions = {key: index for index, key in enumerate(source_ids)}
    order = [positions[key] for key in ids]
    return logits[order], available[order]


def fused_scores(selection, ids, paths):
    recipe = selection["recipe"]
    members = recipe["families"]
    weights = np.asarray(recipe["weights"], dtype=np.float64)
    offsets = np.asarray(recipe["intercepts"], dtype=np.float64)
    if len(members) != len(SHARES) or set(members) != set(SHARES) or recipe["mode"] != "geometric":
        raise ValueError("The saved recipe does not describe submission 1078006")
    if weights.shape != (4,) or not np.isfinite(weights).all() or not (weights > 0).all():
        raise ValueError("Invalid family weights")
    if not np.allclose(weights / weights.sum(), [SHARES[name] for name in members], rtol=0, atol=1e-12):
        raise ValueError("The family weights differ from the scored recipe")
    if offsets.shape != (len(CLASSES),) or not np.isfinite(offsets).all():
        raise ValueError("Invalid country offsets")
    if not ids or len(ids) != len(set(ids)) or any(not key.strip() for key in ids):
        raise ValueError("The ordered clip ID list is empty or contains duplicate or blank IDs")
    result = np.zeros((len(ids), len(CLASSES)), dtype=np.float64)
    total = np.zeros(len(ids), dtype=np.float64)
    for name, weight in zip(members, weights):
        logits, available = load_family(paths[name], ids)
        temperature = float(selection["temperatures"][name])
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"Invalid temperature for {name}")
        scaled = logits / temperature
        centered = scaled - scaled.max(axis=1, keepdims=True)
        log_prob = centered - np.log(np.exp(centered).sum(axis=1, keepdims=True))
        result += log_prob * (weight * available[:, None])
        total += weight * available
    if (total == 0).any():
        first = ids[np.flatnonzero(total == 0)[0]]
        raise ValueError(f"No model evidence for {first}")
    return result / total[:, None] + offsets


def verify_official(path, scores):
    if hashlib.sha256(path.read_bytes()).hexdigest() != OFFICIAL_SHA256:
        raise ValueError("The reference ZIP differs from official submission 1078006")
    with zipfile.ZipFile(path) as archive:
        original = np.loadtxt(io.BytesIO(archive.read("logits.tsv")))
        labels = np.loadtxt(io.BytesIO(archive.read("predictions.tsv")), dtype=int)
    np.testing.assert_allclose(scores, original, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(scores.argmax(axis=1), labels)
    return float(np.max(np.abs(scores - original)))


def write_submission(path, scores):
    if path.exists():
        raise FileExistsError(f"Choose a new output path: {path}")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        partial = Path(temp.name)
    try:
        with zipfile.ZipFile(partial, "w") as archive:
            for name, values, fmt in (
                ("logits.tsv", scores, "%.17g"),
                ("predictions.tsv", scores.argmax(axis=1), "%d"),
            ):
                table = io.StringIO()
                np.savetxt(table, values, fmt=fmt, delimiter="\t")
                entry = zipfile.ZipInfo(name, (2026, 12, 1, 0, 0, 0))
                archive.writestr(entry, table.getvalue(), compress_type=zipfile.ZIP_DEFLATED)
        path.hardlink_to(partial)
    finally:
        partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Apply the final fusion for NADI Task 2 submission 1078006.")
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--ids", required=True, type=Path)
    for name in SHARES:
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--verify-official", type=Path)
    args = parser.parse_args()
    ids = args.ids.read_text().splitlines()
    paths = {name: getattr(args, name) for name in SHARES}
    frozen = args.selection.read_bytes()
    if hashlib.sha256(frozen).hexdigest() not in {SELECTION_SHA256, COMPACT_SELECTION_SHA256}:
        raise ValueError("The calibration file differs from the scored ensemble")
    scores = fused_scores(json.loads(frozen), ids, paths)
    if args.verify_official:
        delta = verify_official(args.verify_official, scores)
        print(f"Matched {len(ids)} official predictions. Maximum absolute score difference {delta:.6g}")
    write_submission(args.output, scores)
    print(f"Wrote {len(ids)} predictions to {args.output}")


if __name__ == "__main__":
    main()

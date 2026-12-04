import argparse
import csv
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LABELS = "MSA BAH TUN ALG EGY IRA JOR KSA KUW LEB LIB MAU MOR OMA PAL QAT SUD SYR UAE YEM".split()
RUNTIMES = ("speech", "text", "cohere", "jais")


def inventory(path):
    with path.open() as file:
        rows = [json.loads(line) for line in file if line.strip()]
    ids = [row["id"] for row in rows]
    if not ids or any(not isinstance(i, str) or not i or "\n" in i or "\r" in i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Use a unique nonempty single-line string id for each recording")
    for row in rows:
        file = path.parent / row["path"]
        if not file.is_file():
            raise FileNotFoundError(f"Missing recording for {row['id']!r}: {file}")
    return ids


def stages(project, manifest, run, programs):
    whisper = run / "whisper.jsonl"
    cohere = run / "cohere.jsonl"
    paired = run / "paired.jsonl"
    layer20 = run / "arabest-layer20.npz"
    baseline = run / "baseline.npz"
    upper = run / "cohere-upper.npz"
    direct = run / "jais-direct.npz"
    stage_e = run / "stage-e.npz"
    families = {name: run / f"{name}.npz" for name in ("incumbent", "external", "lexical", "jais32")}
    audio = ["--project", project, "--audio", manifest]
    location = ["--project", project]
    first = ROOT / "predecessor/first.py"
    second = ROOT / "predecessor/second.py"
    decode = ROOT / "branches/transcribe.py"
    score = ROOT / "branches/score.py"
    jobs = [
        ("speech", first, "acoustic", *audio, "--outdir", run),
        ("text", decode, "whisper", *audio, "--out", whisper),
        ("cohere", decode, "cohere", *audio, "--out", cohere),
        ("text", decode, "pair", "--whisper", whisper, "--cohere", cohere, "--out", paired),
        ("text", first, "combine", *audio, "--whisper", whisper, "--outdir", run),
        ("jais", second, "direct", *audio, "--out", direct),
        ("cohere", second, "upper", *audio, "--out", upper),
        ("text", second, "stage", *location, "--whisper", whisper, "--cohere", cohere, "--out", stage_e),
        ("text", second, "mix", *location, "--baseline", baseline, "--cohere", upper, "--jais", direct,
         "--lexical", stage_e, "--out", families["incumbent"]),
    ]
    for name, runtime in (("external", "text"), ("lexical", "text"), ("jais32", "jais")):
        branch = [runtime, score, name, *location, "--paired", paired, "--out", families[name]]
        if name == "lexical":
            branch.extend(["--acoustic", layer20])
        jobs.append(branch)
    final = ["text", ROOT / "fuse_scores.py", "--selection", ROOT / "example/recipe.json",
             "--ids", run / "ids.txt", "--output", run / "submission.zip"]
    for name, path in families.items():
        final.extend([f"--{name}", path])
    jobs.append(final)
    return [[str(programs[runtime]), *map(str, command)] for runtime, *command in jobs]


def report(directory, ids):
    with zipfile.ZipFile(directory / "submission.zip") as archive:
        labels = [int(line) for line in archive.read("predictions.tsv").splitlines()]
    if len(labels) != len(ids) or any(label < 0 or label >= len(LABELS) for label in labels):
        raise ValueError("Final ZIP contains invalid class indices or row count")
    with (directory / "predictions.tsv").open("x", newline="") as file:
        table = csv.writer(file, delimiter="\t", lineterminator="\n")
        table.writerow(["id", "dialect"])
        table.writerows((identifier, LABELS[label]) for identifier, label in zip(ids, labels))


def run(args):
    project = args.project.resolve()
    manifest = args.audio.resolve()
    target = args.output.absolute()
    ids = inventory(manifest)
    programs = {}
    for name in RUNTIMES:
        entry = getattr(args, f"{name}_python")
        entry = shutil.which(entry) or os.path.abspath(entry)
        if not args.dry_run and not os.access(entry, os.X_OK):
            raise FileNotFoundError(f"Missing {name} Python executable {entry}. See ENVIRONMENTS.md.")
        programs[name] = entry
    if args.dry_run:
        for command in stages(project, manifest, target, programs):
            print(shlex.join(command))
        return
    if target.is_symlink() or (target.exists() and (not target.is_dir() or any(target.iterdir()))):
        raise FileExistsError(f"Output must be a new or empty directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
                       PYTHONNOUSERSITE="1", TOKENIZERS_PARALLELISM="false")
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".nadi-predict-") as temporary:
        directory = Path(temporary) / "results"
        directory.mkdir()
        (directory / "ids.txt").write_text("\n".join(ids) + "\n")
        commands = stages(project, manifest, directory, programs)
        for order, command in enumerate(commands, start=1):
            print(f"[{order}/{len(commands)}] {Path(command[1]).name} {command[2]}", flush=True)
            subprocess.run(command, check=True, env=environment)
        report(directory, ids)
        directory.replace(target)
    print(f"Saved {len(ids)} dialect predictions to {target / 'predictions.tsv'}")


def main():
    parser = argparse.ArgumentParser(description="Apply the 49.66% NADI Task 2 ensemble to new recordings.")
    parser.add_argument("--audio", type=Path, required=True, help="JSONL records with id and path")
    parser.add_argument("--output", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--project", type=Path, default=ROOT, help="Root containing the restored model directories")
    for name in RUNTIMES:
        parser.add_argument(f"--{name}-python", default=str(ROOT / ".venvs" / name / "bin/python"),
                            help=f"Python executable for the {name} runtime")
    parser.add_argument("--dry-run", action="store_true", help="Check the input manifest and print stage commands")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

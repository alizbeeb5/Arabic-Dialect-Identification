import argparse
import hashlib
import json
from pathlib import Path


def matches(path, record):
    if not path.is_file() or path.stat().st_size != record["bytes"]:
        return False
    if record["algorithm"] == "git-blob-sha1":
        checksum = hashlib.sha1()
        checksum.update(f"blob {record['bytes']}\0".encode())
    elif record["algorithm"] == "sha256":
        checksum = hashlib.sha256()
    else:
        raise ValueError(f"Unknown digest algorithm for {path}")
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest() == record["digest"]


def obtain(repo, directory, record, verify_only):
    path = directory / record["file"]
    if matches(path, record):
        return
    if path.exists():
        raise ValueError(f"Existing file differs from the pinned snapshot: {path}")
    if verify_only:
        raise FileNotFoundError(path)
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError

    try:
        downloaded = hf_hub_download(
            repo_id=repo["repo"],
            revision=repo["revision"],
            filename=record["file"],
            local_dir=directory,
        )
    except GatedRepoError:
        url = "https://huggingface.co/" + repo["repo"]
        raise RuntimeError(f"Sign in with your own account and request download access at {url}") from None
    if Path(downloaded).resolve() != path.resolve() or not matches(path, record):
        raise ValueError(f"Downloaded file failed verification: {path}")


def main():
    models = json.loads(Path(__file__).with_name("upstream.json").read_text())["repositories"]
    parser = argparse.ArgumentParser(description="Restore the upstream snapshots used by NADI submission 1078006.")
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--repo", action="append", choices=[repo["repo"] for repo in models])
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--list", action="store_true")
    action.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    for repo in models:
        if args.repo and repo["repo"] not in args.repo:
            continue
        directory = args.project / repo["directory"]
        files = repo["files"]
        size = sum(f["bytes"] for f in files)
        print(f"{repo['repo']} @ {repo['revision']} — {len(files)} files, {size:,} bytes — {directory}", flush=True)
        if args.list:
            continue
        for record in files:
            obtain(repo, directory, record, args.verify_only)
        print(f"Verified {len(files)} files", flush=True)


if __name__ == "__main__":
    main()

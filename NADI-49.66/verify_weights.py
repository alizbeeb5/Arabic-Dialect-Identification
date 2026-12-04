import hashlib
import json
from pathlib import Path


def main():
    project = Path(__file__).resolve().parent
    inventory = json.loads((project / "weights.json").read_text())
    for archive, files in inventory.items():
        for relative, expected in files["files"].items():
            path = project / relative
            if not path.is_file():
                raise SystemExit(f"Missing {relative}. Extract {archive} alongside part 01.")
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected["packaged_sha256"]:
                raise SystemExit(f"File differs from the verified release: {relative}")
        print(f"Verified {len(files['files'])} files from {archive}")


if __name__ == "__main__":
    main()

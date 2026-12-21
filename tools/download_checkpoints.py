"""Download and verify the MP-10 policy bundle from the public release."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

TRAINING = Path(__file__).resolve().parents[1] / "training"
RELEASES = "https://github.com/JingzheShi/TransformableAutoBotSim/releases/download"


def main():
    manifest = json.loads((TRAINING / "checkpoints.json").read_text())
    dest = TRAINING / "checkpoints/mp10"
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        for name, info in manifest["files"].items():
            path = dest / name
            if not path.exists():
                print(f"Downloading {name}", flush=True)
                path = Path(tmp) / name
                with urlopen(f"{RELEASES}/{manifest['release']}/{name}", timeout=90) as src:
                    path.write_bytes(src.read())
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
                    raise SystemExit(f"Checksum mismatch for {path}. No files installed.")
        for path in Path(tmp).iterdir():
            path.rename(dest / path.name)
    print(f"Verified {len(manifest['files'])} policies in {dest}")


if __name__ == "__main__":
    main()

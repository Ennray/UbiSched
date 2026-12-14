"""Cross-platform entry to the unchanged FV037 numerical experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "FV037_22_Business_Scheduling_20261211"


def verify_snapshot():
    manifest = json.loads((ROOT / "docs/fv037/SYNC_MANIFEST.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        path = ROOT / item["path"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise RuntimeError("FV037 snapshot differs: " + item["path"])
    print("FV037 source/config/checkpoint hashes verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "review", "smoke", "train"])
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--reproduce-historical-test", action="store_true")
    args, extra = parser.parse_known_args()
    if args.mode in ("check", "review") and extra:
        parser.error("Unknown arguments: " + " ".join(extra))
    if args.mode == "train" and not args.reproduce_historical_test:
        parser.error("FV037's fixed test set has already been evaluated. Use --reproduce-historical-test only for historical reproduction. New method comparisons need a newly reserved test set.")
    if args.mode != "check" and args.output is None:
        parser.error("--output is required; choose a new output directory")
    if args.output is not None and args.output.exists():
        parser.error("Output directory already exists")
    verify_snapshot()
    if args.mode == "check":
        command = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
    elif args.mode == "review":
        command = [sys.executable, str(ROOT / "tools/review_fv037.py"), "--device", args.device,
                   "--cases", str(args.cases), "--output", str(args.output.resolve())]
    else:
        command = [sys.executable, "-u", str(PACKAGE / "scripts/civil_train.py"),
                   "--mode", args.mode, "--device", args.device,
                   "--output", str(args.output.resolve()), *extra]
    raise SystemExit(subprocess.call(command, cwd=PACKAGE))


if __name__ == "__main__":
    main()

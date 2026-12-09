"""Run Swin occlusion experiments from a single entry point."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "IRUO experiments: baseline, stage3, attention, overlap. "
        "Pet training: baseline, control, attention, overlap, stage3. Pet evaluation: all. "
        "Place experiment-specific options after the experiment name."
    ))
    parser.add_argument("dataset", choices=["iruo", "pet"])
    parser.add_argument("action", choices=["train", "eval"])
    parser.add_argument("experiment")
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    name = args.experiment
    if args.dataset == "pet":
        choices = ["all"] if args.action == "eval" else ["baseline", "control", "attention", "overlap", "stage3"]
        if name not in choices:
            parser.error("Choose one of " + ", ".join(choices))
        script = "pet_experiment.py"
        flags = [args.action]
        if args.action == "train":
            flags.extend(["--variant", name])
    elif name in ("baseline", "stage3", "attention", "overlap"):
        script = f"{name}.py"
        flags = [args.action]
    else:
        parser.error("Unknown IRUO experiment. See experiment.py --help.")
    command = [sys.executable, str(ROOT / args.dataset / script), *flags, *args.options]
    return subprocess.call(command)


if __name__ == "__main__":
    sys.exit(main())

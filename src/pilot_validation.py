"""Convenience entry point for the nine-question pilot evaluation."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path, help="Authorised local workbook")
    args = p.parse_args()
    pilot = Path(__file__).resolve().parents[1] / "pilot"
    if not (pilot / "model" / "selection.json").is_file():
        p.error("First run the UK benchmark and python pilot/select_model.py (see README).")
    for script, options in [("score.py", ["--input", str(args.input)]), ("evaluate.py", []), ("check.py", [])]:
        subprocess.run([sys.executable, str(pilot / script), *options], check=True)


if __name__ == "__main__":
    main()

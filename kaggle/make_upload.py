"""Zip the project for upload as a private Kaggle Dataset.

    python kaggle/make_upload.py                  # code only
    python kaggle/make_upload.py --with-run main2 # also runs/main2, to resume it on Kaggle
    python kaggle/make_upload.py --with-adapter runs/kaggle-main/step_041   # just one adapter, to evaluate it

Takes the files git tracks plus new files git does not ignore, so .env,
outputs/, runs/ and caches stay out (.env is refused even if that changes).
Writes kaggle/upload/honest-support.zip and lists what went in.
"""

import argparse
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "kaggle" / "upload" / "honest-support.zip"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-run", action="append", default=[], help="runs/<name> folder to include (repeatable)")
    parser.add_argument("--with-adapter", action="append", default=[],
                        help="a step folder (e.g. runs/kaggle-main/step_041): its adapter files only, no optimizer state")
    args = parser.parse_args()

    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    files = [ROOT / f for f in listed if (ROOT / f).is_file() and not f.startswith("kaggle/upload/")]
    for name in args.with_run:
        run = ROOT / "runs" / name
        if not run.is_dir():
            raise SystemExit(f"no such run folder: {run}")
        files += [p for p in run.rglob("*") if p.is_file()]
    for folder in args.with_adapter:
        step = ROOT / folder
        needed = [step / "adapter_config.json", step / "adapter_model.safetensors"]
        if not all(p.is_file() for p in needed):
            raise SystemExit(f"no adapter in {step}")
        files += needed
    if any(p.name == ".env" for p in files):
        raise SystemExit("refusing: a .env file would be included")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files):
            z.write(p, p.relative_to(ROOT).as_posix())
    for p in sorted(files):
        print("  ", p.relative_to(ROOT).as_posix())
    print(f"{len(files)} files -> {OUT} ({OUT.stat().st_size / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()

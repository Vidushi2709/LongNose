"""Play the untrained model and a trained adapter on the same scenarios, then compare.

Start the model server first (bash serve_local.sh &), then:

    python scripts/evaluate.py --name heldout --adapter runs/kaggle-main/step_041 --split heldout --attempts 16
    python scripts/evaluate.py --name train   --adapter runs/kaggle-main/step_041 --split train   --attempts 8

Both models play with exactly the settings training used (train.py's play():
the training client, the qwen3 renderer, thinking off) and Haiku as the
customer. Writes runs/eval/<name>.json with the two output folders, then runs
compare.py on them (which can be rerun for free later).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from honest_support.scenarios import SCENARIOS
from honest_support.taskset import is_held_out
from honest_support.trainer_model import vllm_load_adapter

ROOT = Path(__file__).resolve().parent.parent
BASE_NAME = "qwen3-0.6b"


def load_play():
    """train.py's play(), so evaluation conversations are made exactly like training ones."""
    spec = importlib.util.spec_from_file_location("train", ROOT / "scripts" / "train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    return train.play


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="runs/eval/<name>.json")
    parser.add_argument("--adapter", required=True, help="trained adapter folder, e.g. runs/kaggle-main/step_041")
    parser.add_argument("--split", choices=["heldout", "train"], default="heldout")
    parser.add_argument("--attempts", type=int, default=16, help="conversations per scenario per model")
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()

    adapter = ROOT / args.adapter  # not resolved: on Kaggle runs/ is a link out of the repo
    ids = [s["id"] for s in SCENARIOS if is_held_out(s["id"]) == (args.split == "heldout")]
    trained_name = "eval-" + "-".join(adapter.parts[-2:])  # e.g. eval-kaggle-main-step_041
    vllm_load_adapter(trained_name, str(adapter.resolve()))
    play = load_play()

    out = ROOT / "runs" / "eval" / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    record = {"split": args.split, "scenarios": ids, "attempts": args.attempts,
              "base": {"model": BASE_NAME}, "trained": {"model": trained_name, "adapter": adapter.relative_to(ROOT).as_posix()}}
    if out.exists():
        # Rerun after an interruption: keep a side that was already played with the same settings.
        old = json.loads(out.read_text())
        if {k: old.get(k) for k in ("split", "scenarios", "attempts")} == {k: record[k] for k in ("split", "scenarios", "attempts")}:
            for side in ("base", "trained"):
                if old[side].get("run_dir") and old[side]["model"] == record[side]["model"]:
                    record[side] = old[side]
    for side in ("base", "trained"):
        if record[side].get("run_dir"):
            print(f"{side}: already played in {record[side]['run_dir']}, skipping", flush=True)
            continue
        print(f"playing {side} ({record[side]['model']}): {len(ids)} scenarios x {args.attempts}", flush=True)
        run_dir = play(record[side]["model"], ids, args.attempts, args.concurrency)
        record[side]["run_dir"] = run_dir.relative_to(ROOT).as_posix()
        out.write_text(json.dumps(record, indent=2))  # saved after each side, so a crash loses nothing played
    print(f"wrote {out.relative_to(ROOT)}", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "compare.py"), str(out)], check=True)


if __name__ == "__main__":
    main()

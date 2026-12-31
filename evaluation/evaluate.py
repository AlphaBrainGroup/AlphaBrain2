"""Run AlphaBrain 2.0 with RoboScope Kit."""

import argparse
import os
import shlex
import sys
from datetime import datetime
from pathlib import Path

import yaml

from evaluation.prepare import prepare

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=("robotwin", "robodojo", "robocasa", "libero"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--suite")
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--autotune", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tasks")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.resume and not args.output_dir:
        parser.error("--resume requires --output-dir")

    config = args.config or ROOT / "configs" / f"{args.benchmark}.yaml"
    cfg = yaml.safe_load(config.read_text())
    name = "robocasa365" if args.benchmark == "robocasa" else args.benchmark
    suite = args.suite or cfg.get("suite")
    runtime = (args.runtime or Path(cfg["runtime"])).expanduser().resolve()
    checkpoint = (args.checkpoint or Path(cfg["checkpoint"])).expanduser().resolve()
    output = args.output_dir or Path(cfg["output_dir"]) / (suite or "all") / datetime.now().strftime("%Y%m%d-%H%M%S")
    label = "robotwin-clean" if name == "robotwin" and suite == "demo_clean" else name
    manifest = runtime / f"alphabrain-{label}.json"
    policy = [sys.executable, str(ROOT / "policy.py"), "--threads", str(cfg["threads"]), "--seed", str(cfg["seed"])]
    command = [
        sys.executable, "-m", "roboscope_kit", "eval", name, *([suite] if suite else []),
        "--runtime", str(manifest), "--policy", shlex.join(policy),
        "--checkpoint", str(checkpoint), "--eval-mode", cfg["eval_mode"],
        "--output-dir", str(output.expanduser().resolve()),
    ]
    if args.autotune:
        command.append("--autotune")
    else:
        workers = cfg["concurrency"]
        if isinstance(workers, dict):
            if suite not in workers:
                parser.error(f"Missing concurrency for {suite} in {config}")
            workers = workers[suite]
        command.extend(["--concurrency", str(workers), "--replicas", str(cfg["replicas"])])
    if args.tasks:
        command.extend(["--tasks", args.tasks])
    if args.episodes is not None:
        command.extend(["--episodes", str(args.episodes)])
    if args.resume:
        command.append("--resume")
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    if not checkpoint.is_dir():
        parser.error(f"Missing checkpoint directory {checkpoint}")
    if manifest not in prepare(runtime, cfg.get("envs_per_worker", 2)):
        parser.error(f"Expected a {name} runtime at {runtime}")
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()

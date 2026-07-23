from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path


MODELS = ("m2ddi", "static_fusion", "ensemble", "structural", "functional", "relational")
SEEDS = (1, 2, 3, 4, 5)


def flatten_complete(path: Path) -> dict[str, float]:
    return json.loads(path.read_text(encoding="utf-8"))["complete"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the registered six-model, five-seed protocol")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--robustness", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for model in MODELS:
        rows = []
        for seed in SEEDS:
            checkpoint = args.output_dir / model / f"seed-{seed}.pt"
            report = args.output_dir / model / f"seed-{seed}.json"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "m2ddi.train",
                    "--config",
                    str(args.config),
                    "--data-dir",
                    str(args.data_dir),
                    "--output",
                    str(checkpoint),
                    "--model",
                    model,
                    "--seed",
                    str(seed),
                ],
                check=True,
            )
            command = [
                sys.executable,
                "-m",
                "m2ddi.evaluate",
                "--checkpoint",
                str(checkpoint),
                "--data-dir",
                str(args.data_dir),
                "--output",
                str(report),
                "--seed",
                str(seed),
            ]
            if args.robustness:
                command.append("--robustness")
            subprocess.run(command, check=True)
            rows.append(flatten_complete(report))
        summary[model] = {
            metric: {
                "mean": statistics.fmean(row[metric] for row in rows),
                "std": statistics.stdev(row[metric] for row in rows),
            }
            for metric in rows[0]
        }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()


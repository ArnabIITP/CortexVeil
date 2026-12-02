"""End-to-end reproducible runner for CortexVeil (EEGMMIDB ingestion -> ONNX sanitizer -> .ncc BIDS demo)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def build_stages(
    workers: int = 10,
    sanitizer_epochs: int = 20,
    adaptive_epochs: int = 30,
) -> list[tuple[str, list[str]]]:
    """Return ordered ``(stage_name, command_argv)`` pipeline stages."""
    py = sys.executable
    return [
        (
            "ingest",
            [py, "-m", "src.ingest", "--start-subject", "1", "--end-subject", "109", "--workers", str(workers)],
        ),
        ("preprocess", [py, "-m", "src.preprocess"]),
        (
            "subject_id_all_to_mi",
            [py, "-m", "src.train_subject_id", "--tasks", "subject_id_all_to_mi", "--epochs", "50"],
        ),
        (
            "subject_id_mi_only",
            [py, "-m", "src.train_subject_id", "--tasks", "subject_id_mi_only", "--epochs", "60"],
        ),
        (
            "mi_utility_baselines",
            [
                py,
                "-m",
                "src.train_mi_utility",
                "--tasks",
                "mi_2class_run_disjoint",
                "mi_2class_cross_subject",
                "mi_4class_run_disjoint",
                "mi_4class_cross_subject",
            ],
        ),
        ("aggregate_baselines", [py, "-m", "src.evaluate_benchmarks"]),
        (
            "train_sanitizer",
            [
                py,
                "-m",
                "src.train_sanitizer",
                "--epochs",
                str(sanitizer_epochs),
                "--steps-per-epoch",
                "80",
                "--bottleneck-dim",
                "16",
                "--n-adv-steps",
                "2",
            ],
        ),
        (
            "eval_and_export_onnx",
            [py, "-m", "src.eval_sanitizer", "--adaptive-epochs", str(adaptive_epochs)],
        ),
        ("report", [py, str(ROOT_DIR / "scripts" / "generate_sanitizer_report.py")]),
        ("bids_demo", [py, "-m", "src.ncc.cli", "demo-bids"]),
        ("tests", [py, "-m", "pytest", "-v"]),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce CortexVeil EEG sanitization & .ncc pipeline")
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["all"],
        help="Stage names to run or 'all'",
    )
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--sanitizer-epochs", type=int, default=20)
    parser.add_argument("--adaptive-epochs", type=int, default=30)
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    args = parser.parse_args()

    all_stages = build_stages(
        workers=args.workers,
        sanitizer_epochs=args.sanitizer_epochs,
        adaptive_epochs=args.adaptive_epochs,
    )
    selected = (
        all_stages
        if "all" in args.stages
        else [(name, cmd) for name, cmd in all_stages if name in set(args.stages)]
    )
    if not selected:
        valid = [name for name, _ in all_stages]
        raise SystemExit(f"No matching stages in {args.stages}. Valid stages: {valid}")

    for name, cmd in selected:
        print(f"[reproduce:{name}] {' '.join(cmd)}", flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT_DIR, check=True)


if __name__ == "__main__":
    main()

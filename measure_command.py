#!/usr/bin/env python3
"""
Run a command, capture its wall-clock time and peak memory, and append the data
to a metrics CSV. Intended to be invoked from run_full_pipeline.sh.
"""

from __future__ import annotations

import argparse
import csv
import os
import shlex
import subprocess
import sys
import time
import resource


def ensure_header(path: str, fieldnames: list[str]) -> csv.writer:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    file_exists = os.path.exists(path)
    need_header = not file_exists or os.path.getsize(path) == 0
    fh = open(path, "a", newline="", encoding="utf-8")
    writer = csv.writer(fh)
    if need_header:
        writer.writerow(fieldnames)
    return fh, writer


def format_command(cmd: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def measure_and_run(stage: str, task: str, metrics_file: str, command: list[str]) -> int:
    start = time.perf_counter()
    try:
        proc = subprocess.run(command, check=False)
    except FileNotFoundError as exc:
        raise SystemExit(f"Command not found for task '{task}': {exc}")
    elapsed = time.perf_counter() - start

    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    max_rss = float(usage.ru_maxrss)
    if sys.platform == "darwin":
        # macOS reports ru_maxrss in bytes; convert to KB for consistency
        max_rss /= 1024.0

    fh, writer = ensure_header(
        metrics_file,
        [
            "stage",
            "task",
            "wall_time_sec",
            "user_cpu_sec",
            "system_cpu_sec",
            "max_rss_kb",
            "minor_faults",
            "major_faults",
            "block_inputs",
            "block_outputs",
            "voluntary_ctx_switches",
            "involuntary_ctx_switches",
            "command",
        ],
    )
    try:
        writer.writerow([
            stage,
            task,
            f"{elapsed:.6f}",
            f"{usage.ru_utime:.6f}",
            f"{usage.ru_stime:.6f}",
            f"{max_rss:.2f}",
            int(getattr(usage, "ru_minflt", 0)),
            int(getattr(usage, "ru_majflt", 0)),
            int(getattr(usage, "ru_inblock", 0)),
            int(getattr(usage, "ru_oublock", 0)),
            int(getattr(usage, "ru_nvcsw", 0)),
            int(getattr(usage, "ru_nivcsw", 0)),
            format_command(command),
        ])
    finally:
        fh.close()

    return proc.returncode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure runtime/memory for a command.")
    parser.add_argument("--stage", required=True, help="Logical pipeline stage name.")
    parser.add_argument("--task", required=True, help="Human-friendly task identifier.")
    parser.add_argument("--metrics_file", required=True, help="CSV to append metrics to.")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Command to execute.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if not args.command:
        raise SystemExit("No command specified to measure.")
    rc = measure_and_run(args.stage, args.task, args.metrics_file, args.command)
    sys.exit(rc)


if __name__ == "__main__":
    main()

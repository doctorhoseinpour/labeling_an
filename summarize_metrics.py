#!/usr/bin/env python3
"""
Aggregate per-command metrics into per-stage and pipeline totals.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize pipeline metrics.")
    parser.add_argument("--details_file", required=True, help="Per-command metrics CSV.")
    parser.add_argument("--summary_file", required=True, help="Destination summary CSV.")
    parser.add_argument("--pipeline_time", type=float, default=None,
                        help="Measured wall time for entire pipeline (seconds).")
    return parser.parse_args()


def ensure_dataframe(path: str) -> pd.DataFrame:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame(columns=["stage", "task", "wall_time_sec", "max_rss_kb", "command"])
    df = pd.read_csv(path)
    return df


def summarize(df: pd.DataFrame, pipeline_time: float | None) -> pd.DataFrame:
    numeric_sum_cols = [
        "wall_time_sec",
        "user_cpu_sec",
        "system_cpu_sec",
        "minor_faults",
        "major_faults",
        "block_inputs",
        "block_outputs",
        "voluntary_ctx_switches",
        "involuntary_ctx_switches",
    ]
    numeric_max_cols = ["max_rss_kb"]

    for col in numeric_sum_cols + numeric_max_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        else:
            df[col] = 0.0

    if df.empty:
        data = []
    else:
        grouped = df.groupby("stage", dropna=False)
        data = []
        for stage, grp in grouped:
            row = {
                "stage": stage,
                "num_commands": int(len(grp)),
            }
            for col in numeric_sum_cols:
                row[col] = grp[col].sum()
            for col in numeric_max_cols:
                row[col] = grp[col].max()
            data.append(row)

    total_row = {
        "stage": "pipeline_total",
        "num_commands": int(df.shape[0]),
    }
    for col in numeric_sum_cols:
        if col == "wall_time_sec" and pipeline_time is not None:
            total_row[col] = pipeline_time
        else:
            total_row[col] = sum(row.get(col, 0.0) for row in data)
    for col in numeric_max_cols:
        total_row[col] = max((row.get(col, 0.0) for row in data), default=0.0)
    data.append(total_row)

    columns = ["stage", "num_commands"] + numeric_sum_cols + numeric_max_cols
    return pd.DataFrame(data)[columns]


def main() -> None:
    args = parse_args()
    df = ensure_dataframe(args.details_file)
    summary = summarize(df, args.pipeline_time)
    Path(args.summary_file).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary_file, index=False)
    print(f"Wrote pipeline cost summary to {args.summary_file}")


if __name__ == "__main__":
    main()

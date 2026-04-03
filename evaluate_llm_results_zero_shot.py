from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

CLASSES = ["bug", "question", "feature"]


def _norm(s: str) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    return re.sub(r"\s+", " ", str(s)).strip()


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _have_all(df: pd.DataFrame, cols: List[str]) -> bool:
    return all(c in df.columns for c in cols)


def _add_key(df: pd.DataFrame, cols: List[str], key_name: str = "_key") -> pd.DataFrame:
    df = df.copy()
    parts = []
    for c in cols:
        if c not in df.columns:
            raise ValueError(f"Missing column '{c}' in df with columns: {list(df.columns)}")
        parts.append(df[c].map(_norm).astype(str))
    df[key_name] = pd.Series(["||".join(x) for x in zip(*parts)], index=df.index)
    return df


def _smart_merge(
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    verbose: bool = False
) -> Tuple[pd.DataFrame, List[str]]:
    if "labels" not in gt_df.columns:
        raise ValueError("Ground-truth CSV missing 'labels' column.")
    if "predicted_label" not in pred_df.columns:
        raise ValueError("Predictions CSV missing 'predicted_label' column.")

    candidates = [
        ["repo", "created_at", "title", "body"],
        ["repo", "created_at", "title"],
        ["repo", "created_at", "body"],
        ["repo", "title", "body"],
        ["created_at", "title", "body"],
        ["repo", "title"],
        ["repo", "body"],
        ["created_at", "title"],
        ["created_at", "body"],
        ["title", "body"],
        ["title"],
        ["body"],
    ]
    candidates = [cols for cols in candidates if _have_all(gt_df, cols) and _have_all(pred_df, cols)]
    if not candidates:
        A = gt_df.copy()
        B = pred_df.copy()
        A["_key"] = A.index.astype(str)
        B["_key"] = B.index.astype(str)
        merged = A.merge(B[["_key", "predicted_label"]], on="_key", how="inner")
        if verbose:
            print("[WARN] No common merge columns; using row-index fallback.")
        return merged, ["__index__"]

    best_merge = None
    best_cols: List[str] = []
    best_size = -1

    for cols in candidates:
        A = _add_key(gt_df, cols, "_key")
        B = _add_key(pred_df, cols, "_key")
        B = B.drop_duplicates(subset=["_key"], keep="first")
        m = A.merge(B[["_key", "predicted_label"]], on="_key", how="inner")
        size = len(m)
        if verbose:
            print(f"Trying key {cols} -> matches: {size}")
        if size > best_size:
            best_size = size
            best_merge = m
            best_cols = cols

    if verbose:
        print(f"Selected key {best_cols} with {best_size} matches.")

    return best_merge if best_merge is not None else pd.DataFrame(), best_cols


def _plot_confusion(y_true: List[str], y_pred: List[str], labels: List[str], title: str, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig = plt.figure()
    ax = fig.add_subplot(111)
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_per_class_bars(group_name: str, p: np.ndarray, r: np.ndarray, f1: np.ndarray, out_dir: Path) -> None:
    metrics = {"precision": p, "recall": r, "f1": f1}
    safe = group_name.replace("/", "_")
    for metric, vals in metrics.items():
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.bar(CLASSES, vals)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel(metric.capitalize())
        ax.set_title(f"{group_name} — {metric.capitalize()} by Class")
        fig.tight_layout()
        fig.savefig(out_dir / f"{safe}_per_class_{metric}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def _evaluate(df: pd.DataFrame, plots_dir: Path, verbose: bool = False) -> dict:
    y_true = df["labels"].tolist()
    y_pred = df["predicted_label"].tolist()

    acc = accuracy_score(y_true, y_pred)
    p, r, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    macro_p = float(np.mean(p))
    macro_r = float(np.mean(r))
    macro_f1 = float(np.mean(f1))

    plots_dir.mkdir(parents=True, exist_ok=True)
    _plot_confusion(y_true, y_pred, CLASSES, "Zero-Shot Confusion Matrix", plots_dir / "confusion_matrix.png")
    _plot_per_class_bars("zero_shot", p, r, f1, plots_dir)

    if verbose:
        print(f"n={len(y_true)}  acc={acc:.4f}  macro_f1={macro_f1:.4f}")

    return {
        "project": "ALL",
        "accuracy": float(acc),
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "f1_bug": float(f1[CLASSES.index("bug")]) if "bug" in CLASSES else 0.0,
        "f1_question": float(f1[CLASSES.index("question")]) if "question" in CLASSES else 0.0,
        "f1_feature": float(f1[CLASSES.index("feature")]) if "feature" in CLASSES else 0.0,
        "support_total": int(len(y_true)),
    }


def main():
    ap = argparse.ArgumentParser(description="Evaluate zero-shot LLM predictions.")
    ap.add_argument("--gt_file", type=str, required=True, help="Ground-truth CSV with 'labels'.")
    ap.add_argument("--preds_file", type=str, required=True, help="Predictions CSV with 'predicted_label'.")
    ap.add_argument("--plots_dir", type=str, required=True, help="Directory to save plots.")
    ap.add_argument("--out_csv", type=str, required=True, help="Output CSV for metrics.")
    ap.add_argument("--verbose", action="store_true", help="Verbose logging.")
    args = ap.parse_args()

    gt_path = Path(args.gt_file)
    pred_path = Path(args.preds_file)
    plots_dir = Path(args.plots_dir)
    out_csv = Path(args.out_csv)

    if not gt_path.exists():
        raise SystemExit(f"Ground-truth file not found: {gt_path}")
    if not pred_path.exists():
        raise SystemExit(f"Predictions file not found: {pred_path}")

    gt_df = _read_csv(gt_path)
    pred_df = _read_csv(pred_path)

    merged, key_cols = _smart_merge(gt_df, pred_df, verbose=args.verbose)
    if merged.empty:
        raise SystemExit("No rows matched between ground-truth and predictions.")

    result = _evaluate(merged, plots_dir, verbose=args.verbose)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([result]).to_csv(out_csv, index=False)
    if args.verbose:
        print(f"Wrote metrics to {out_csv}. Merge used columns: {key_cols}")


if __name__ == "__main__":
    main()

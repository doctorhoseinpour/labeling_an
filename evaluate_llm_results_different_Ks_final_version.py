# evaluate_llm_results.py  (multi-K compatible; single-K unchanged)
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

CLASSES = ["bug", "question", "feature"]


# -----------------------------
# Utilities (unchanged spirit)
# -----------------------------
def _norm(s: str) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    return re.sub(r"\s+", " ", str(s)).strip()

def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)

def _have_all(df: pd.DataFrame, cols: List[str]) -> bool:
    return all(c in df.columns for c in cols)

def _ensure_labels_column(df: pd.DataFrame) -> pd.DataFrame:
    """Accept 'labels' or 'label' (normalized to 'labels')."""
    if "labels" in df.columns:
        return df
    if "label" in df.columns:
        df = df.copy()
        df["labels"] = df["label"]
        return df
    raise ValueError(f"DataFrame missing label column. Expected 'labels' or 'label'. Got: {list(df.columns)}")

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
    gt_df = _ensure_labels_column(gt_df)
    pred_df = pred_df.copy()
    if "predicted_label" not in pred_df.columns:
        raise ValueError("Predictions CSV missing 'predicted_label' column.")

    candidates = [
        ["repo","created_at","title","body"],
        ["repo","created_at","title"],
        ["repo","created_at","body"],
        ["repo","title","body"],
        ["created_at","title","body"],
        ["repo","title"],
        ["repo","body"],
        ["created_at","title"],
        ["created_at","body"],
        ["title","body"],
        ["title"],
        ["body"],
    ]
    candidates = [cols for cols in candidates if _have_all(gt_df, cols) and _have_all(pred_df, cols)]
    if not candidates:
        A = gt_df.copy(); B = pred_df.copy()
        A["_key"] = A.index.astype(str); B["_key"] = B.index.astype(str)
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
        m = A.merge(B[["_key","predicted_label"]], on="_key", how="inner")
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


# -----------------------------
# Plot helpers (same look)
# -----------------------------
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
        ax.figure.savefig(out_dir / f"{safe}_per_class_{metric}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

def _plot_project_summary(all_rows: List[dict], out_dir: Path) -> None:
    rows = [r for r in all_rows if r["project"] != "ALL"]
    if not rows:
        return
    projects = [r["project"] for r in rows]
    accs = [r["accuracy"] for r in rows]
    macro_f1s = [r["macro_f1"] for r in rows]

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.bar(projects, accs)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title("LLM Labeling — Accuracy by Project")
    ax.tick_params(axis='x', rotation=45)
    fig.tight_layout()
    fig.savefig(out_dir / "summary_accuracy_by_project.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.bar(projects, macro_f1s)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Macro F1")
    ax.set_title("LLM Labeling — Macro-F1 by Project")
    ax.tick_params(axis='x', rotation=45)
    fig.tight_layout()
    fig.savefig(out_dir / "summary_macro_f1_by_project.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

def _plot_overall_summary(overall_row: dict, out_dir: Path) -> None:
    names = ["Accuracy", "Macro-Precision", "Macro-Recall", "Macro-F1"]
    vals = [
        overall_row["accuracy"],
        overall_row["macro_precision"],
        overall_row["macro_recall"],
        overall_row["macro_f1"],
    ]
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.bar(names, vals)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Overall Evaluation Metrics")
    ax.tick_params(axis='x', rotation=20)
    fig.tight_layout()
    fig.savefig(out_dir / "overall_summary_metrics.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

def _plot_by_k(lines: Dict[str, List[float]], ks: List[int], out_path: Path, ylabel: str, title: str) -> None:
    """Simple line plot comparing metrics across K."""
    fig = plt.figure()
    ax = fig.add_subplot(111)
    x = ks
    for name, vals in lines.items():
        ax.plot(x, vals, marker="o", label=name)
    ax.set_xlabel("top_k")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(ks)
    ax.set_ylim(0, 1.0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# Core evaluation (reused)
# -----------------------------
def _evaluate_one_group(group_name: str, df: pd.DataFrame, plots_dir: Path, verbose: bool=False) -> dict:
    y_true = df["labels"].tolist()
    y_pred = df["predicted_label"].tolist()

    acc = accuracy_score(y_true, y_pred)
    p, r, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    macro_p = float(np.mean(p))
    macro_r = float(np.mean(r))
    macro_f1 = float(np.mean(f1))

    plots_dir.mkdir(parents=True, exist_ok=True)

    safe = group_name.replace("/", "_")
    cm_path = plots_dir / f"{safe}_llm_confusion_matrix.png"
    _plot_confusion(y_true, y_pred, labels=CLASSES, title=f"{group_name} — Confusion Matrix", out_path=cm_path)

    _plot_per_class_bars(group_name, p, r, f1, plots_dir)

    if verbose:
        print(f"\n[{group_name}] n={len(y_true)}  acc={acc:.4f}  macro_f1={macro_f1:.4f}")
        for lbl, pp, rr, ff, ss in zip(CLASSES, p, r, f1, support):
            print(f"  - {lbl:8s}  P={pp:.3f}  R={rr:.3f}  F1={ff:.3f}  support={ss}")

    return {
        "project": group_name,
        "n": int(len(y_true)),
        "accuracy": float(acc),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "precision_bug": float(p[0]), "recall_bug": float(r[0]), "f1_bug": float(f1[0]), "support_bug": int(support[0]),
        "precision_question": float(p[1]), "recall_question": float(r[1]), "f1_question": float(f1[1]), "support_question": int(support[1]),
        "precision_feature": float(p[2]), "recall_feature": float(r[2]), "f1_feature": float(f1[2]), "support_feature": int(support[2]),
        "confusion_matrix_png": str(cm_path),
    }

def evaluate_single_run(
    gt_file: Path,
    preds_file: Path,
    plots_dir: Path,
    out_csv: Path,
    verbose: bool=False
) -> dict:
    """Old single-run behavior (returned overall row)."""
    if not gt_file.exists():
        raise SystemExit(f"Ground-truth file not found: {gt_file}")
    if not preds_file.exists():
        raise SystemExit(f"Predictions file not found: {preds_file}")

    gt_df = _read_csv(gt_file)
    pred_df = _read_csv(preds_file)

    gt_df = _ensure_labels_column(gt_df)
    gt_df["labels"] = gt_df["labels"].astype(str).str.strip().str.lower()

    pred_df["predicted_label"] = pred_df["predicted_label"].astype(str).str.strip().str.lower()

    merged, key_cols = _smart_merge(gt_df, pred_df, verbose=verbose)

    merged = merged[merged["labels"].isin(CLASSES)]
    merged = merged[merged["predicted_label"].isin(CLASSES)]
    merged = merged.dropna(subset=["labels", "predicted_label"])

    if len(merged) == 0:
        raise SystemExit("No rows left after merge and label filtering. Check identifiers and columns.")

    if verbose:
        print(f"\nMerged rows: {len(merged)} using key: {key_cols}")
        print(f"GT rows: {len(gt_df)}, Pred rows: {len(pred_df)}")

    all_metrics: List[dict] = []
    y_true_all: List[str] = []
    y_pred_all: List[str] = []

    if "repo" in merged.columns and merged["repo"].notna().any():
        for repo, g in merged.groupby(merged["repo"].fillna("UNKNOWN_REPO")):
            m = _evaluate_one_group(str(repo), g, plots_dir=plots_dir, verbose=verbose)
            all_metrics.append(m)
            y_true_all.extend(g["labels"].tolist())
            y_pred_all.extend(g["predicted_label"].tolist())
        _plot_project_summary(all_metrics, plots_dir)
    else:
        y_true_all = merged["labels"].tolist()
        y_pred_all = merged["predicted_label"].tolist()

    overall_acc = accuracy_score(y_true_all, y_pred_all) if y_true_all else 0.0
    p, r, f1, support = precision_recall_fscore_support(y_true_all, y_pred_all, labels=CLASSES, zero_division=0)
    macro_p = float(np.mean(p)); macro_r = float(np.mean(r)); macro_f1 = float(np.mean(f1))

    plots_dir.mkdir(parents=True, exist_ok=True)

    overall_plot = plots_dir / "ALL_llm_confusion_matrix.png"
    if len(y_true_all) > 0:
        cm = confusion_matrix(y_true_all, y_pred_all, labels=CLASSES)
        fig = plt.figure()
        ax = fig.add_subplot(111)
        im = ax.imshow(cm, interpolation="nearest")
        ax.set_title("ALL — Confusion Matrix")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_xticks(np.arange(len(CLASSES)))
        ax.set_yticks(np.arange(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=45, ha="right")
        ax.set_yticklabels(CLASSES)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(overall_plot, dpi=150, bbox_inches="tight")
        plt.close(fig)

    _plot_per_class_bars("ALL", p, r, f1, plots_dir)

    overall_row = {
        "project": "ALL",
        "n": int(len(y_true_all)),
        "accuracy": float(overall_acc),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "precision_bug": float(p[0]), "recall_bug": float(r[0]), "f1_bug": float(f1[0]), "support_bug": int(support[0]),
        "precision_question": float(p[1]), "recall_question": float(r[1]), "f1_question": float(f1[1]), "support_question": int(support[1]),
        "precision_feature": float(p[2]), "recall_feature": float(r[2]), "f1_feature": float(f1[2]), "support_feature": int(support[2]),
        "confusion_matrix_png": str(overall_plot),
    }
    all_metrics.append(overall_row)

    _plot_overall_summary(overall_row, plots_dir)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_metrics).to_csv(out_csv, index=False)

    if verbose:
        print(f"\nOverall n={overall_row['n']}  acc={overall_row['accuracy']:.4f}  macro_f1={overall_row['macro_f1']:.4f}")
        print(f"Summary written to {out_csv}")
        print(f"Plots saved to {plots_dir}")

    return overall_row


# -----------------------------
# CLI
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    # Single-K (legacy) flags:
    ap.add_argument("--gt_file", type=str, default="code/merged_fewshot_issues.csv",
                    help="Ground-truth issues CSV (has 'labels' or 'label').")
    ap.add_argument("--preds_file", type=str, default="code/results/predictions/llm_predictions.csv",
                    help="Predictions CSV (has 'predicted_label' and identifying columns).")
    ap.add_argument("--plots_dir", type=str, default="code/results/plots",
                    help="Directory for plots.")
    ap.add_argument("--out_csv", type=str, default="code/results/predictions/llm_eval_summary.csv",
                    help="Path to write single-run summary CSV.")
    ap.add_argument("--verbose", action="store_true")

    # Multi-K (new) flags; if provided, triggers multi-K mode:
    ap.add_argument("--top_ks", type=str, default="",  # e.g. "1,3,5,10"
                    help="Comma-separated list of K values. If set, runs multi-K mode.")
    ap.add_argument("--preds_pattern", type=str, default="code/results/predictions/llm_predictions_topk{K}.csv",
                    help="Pattern for predictions file per K (must contain '{K}').")
    ap.add_argument("--plots_dir_root", type=str, default="code/results/plots/by_k",
                    help="Root directory for per-K plot subfolders.")
    ap.add_argument("--out_csv_by_k", type=str, default="code/results/predictions/llm_eval_summary_by_k.csv",
                    help="Combined CSV with one row per K (overall metrics).")

    args = ap.parse_args()

    # Multi-K mode?
    if args.top_ks.strip():
        ks = [int(x) for x in re.split(r"[,\s]+", args.top_ks.strip()) if x]
        gt_path = Path(args.gt_file)
        root_plots = Path(args.plots_dir_root)
        out_rows: List[Dict[str, float]] = []

        accs: List[float] = []
        f1s:  List[float] = []
        f1_bug: List[float] = []
        f1_feat: List[float] = []
        f1_q: List[float] = []

        for k in ks:
            preds_path = Path(args.preds_pattern.format(K=k))
            plots_k = root_plots / f"topk{k}"
            out_csv_k = Path(args.out_csv).with_name(f"{Path(args.out_csv).stem}_topk{k}.csv")

            try:
                overall = evaluate_single_run(
                    gt_file=gt_path,
                    preds_file=preds_path,
                    plots_dir=plots_k,
                    out_csv=out_csv_k,
                    verbose=args.verbose
                )
            except SystemExit as e:
                print(f"[WARN] Skipping K={k}: {e}")
                continue

            # record overall row + K
            row = {"K": k, **overall}
            out_rows.append(row)

            accs.append(overall["accuracy"])
            f1s.append(overall["macro_f1"])
            f1_bug.append(overall["f1_bug"])
            f1_feat.append(overall["f1_feature"])
            f1_q.append(overall["f1_question"])

        if not out_rows:
            print("No Ks evaluated. Check your --top_ks and --preds_pattern files.")
            return

        # combined CSV (by K)
        out_df = pd.DataFrame(out_rows).sort_values("K")
        Path(args.out_csv_by_k).parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(args.out_csv_by_k, index=False)
        print(f"Combined summary written to {args.out_csv_by_k}")

        # combined plots
        ks_sorted = sorted([r["K"] for r in out_rows])
        # Accuracy & Macro-F1 vs K
        _plot_by_k(
            {"Accuracy": [r for _, r in sorted(zip(ks, accs))],
             "Macro-F1": [r for _, r in sorted(zip(ks, f1s))]},
            ks_sorted,
            Path(args.plots_dir_root) / "overall_accuracy_macroF1_by_k.png",
            ylabel="Score",
            title="Overall Accuracy & Macro-F1 vs top_k"
        )
        # Per-class F1 vs K
        _plot_by_k(
            {"bug": [r for _, r in sorted(zip(ks, f1_bug))],
             "feature": [r for _, r in sorted(zip(ks, f1_feat))],
             "question": [r for _, r in sorted(zip(ks, f1_q))]},
            ks_sorted,
            Path(args.plots_dir_root) / "per_class_F1_by_k.png",
            ylabel="F1",
            title="Per-class F1 vs top_k"
        )
        print(f"Comparison plots saved under {args.plots_dir_root}")
        return

    # --------- Single-K (legacy) mode (unchanged behavior) ----------
    overall = evaluate_single_run(
        gt_file=Path(args.gt_file),
        preds_file=Path(args.preds_file),
        plots_dir=Path(args.plots_dir),
        out_csv=Path(args.out_csv),
        verbose=args.verbose
    )
    # (prints handled in evaluate_single_run)


if __name__ == "__main__":
    main()

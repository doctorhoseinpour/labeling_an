import argparse
import os
from collections import Counter
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

VALID_LABELS = ["bug", "question", "feature"]

def _plot_bar(projects, vals, title, out_path, extra_texts=None):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.bar(projects, vals, color='skyblue')
    ax.set_ylabel('Majority Match Accuracy (%)', fontsize=12)
    ax.set_xlabel('Projects', fontsize=12)
    ax.set_title(title, fontsize=16, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    for idx, bar in enumerate(bars):
        yval = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width()/2.0,
            yval + 1,
            f'{yval:.1f}%',
            ha='center',
            va='bottom'
        )
        if extra_texts and idx < len(extra_texts):
            ax.text(
                bar.get_x() + bar.get_width()/2.0,
                yval / 2,
                extra_texts[idx],
                ha='center',
                va='center',
                fontsize=9
            )
    ymax = max(vals) if len(vals) else 100
    ax.set_ylim(0, ymax * 1.2 if vals else 100)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved to {out_path}")

def _per_test_percentages_robust(df: pd.DataFrame, top_k: int) -> List[Dict[str, object]]:
    """
    Robustly compute per-test MAJORITY correctness for an arbitrary top_k.

    Behaviour:
      - for each test issue:
          1. collect up to `top_k` neighbor rows
          2. count how many neighbors share the 'labels' of the test issue
          3. mark SUCCESS if match_count >= strict majority (floor(top_k/2)+1)
          4. score for this test is 100 if SUCCESS else 0
      - returns [{'repo': <repo or None>, 'pct': 0 or 100, 'matches': int, 'top_k': int, 'majority_threshold': int}, ...]

    Notes:
    - 'test' rows are detected by `type` containing 'test' (case-insensitive).
    - If no explicit 'test' rows exist, fallback assumes fixed blocks with stride (top_k + 1).
    - Incomplete neighbor blocks (< top_k rows) are skipped.
    """
    if 'labels' not in df.columns:
        print("Warning: 'labels' column is missing. Cannot compute similarity.")
        return []

    df = df.reset_index(drop=True)
    has_type = 'type' in df.columns

    # Detect tests
    if has_type:
        test_mask = df['type'].astype(str).str.contains(r'\btest\b', case=False, na=False)
        test_idxs = df.index[test_mask].tolist()
    else:
        test_idxs = []

    # Heuristic fallback: every 11th row is a test if none detected
    if not test_idxs and len(df) >= top_k + 1:
        test_idxs = list(range(0, len(df), top_k + 1))

    rows_out = []
    for i in test_idxs:
        # Build neighbor block: take next rows until we collect 10 NON-test rows
        neighbors = []
        j = i + 1
        while j < len(df) and len(neighbors) < top_k:
            if has_type:
                # stop if we hit next test row early
                if str(df.loc[j, 'type']).lower().find('test') != -1:
                    break
            neighbors.append(df.iloc[j])
            j += 1

        # Require full block of top_k
        if len(neighbors) < top_k:
            continue

        test_label = df.loc[i, 'labels']
        neighbor_labels = [r.get('labels', None) for r in neighbors]
        match_count = sum(1 for lbl in neighbor_labels if lbl == test_label)

        majority_threshold = (top_k // 2) + 1
        success = (match_count >= majority_threshold)
        pct = 100.0 if success else 0.0

        counts = Counter(lbl for lbl in neighbor_labels if isinstance(lbl, str))
        predicted_label = None
        if counts:
            predicted_label = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

        repo = df.loc[i, 'repo'] if 'repo' in df.columns else None
        rows_out.append({
            'repo': repo,
            'pct': float(pct),
            'matches': int(match_count),
            'top_k': int(top_k),
            'majority_threshold': int(majority_threshold),
            'true_label': test_label,
            'predicted_label': predicted_label,
        })

    return rows_out


def _calc_classification_metrics(rows: List[Dict[str, object]]) -> Dict[str, float]:
    y_true = [r.get('true_label') for r in rows if r.get('predicted_label') is not None]
    y_pred = [r.get('predicted_label') for r in rows if r.get('predicted_label') is not None]
    if not y_true:
        return {
            'macro_precision': 0.0,
            'macro_recall': 0.0,
            'macro_f1': 0.0,
            'accuracy_pct': 0.0,
        }

    p, r, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=VALID_LABELS,
        zero_division=0
    )
    macro_precision = float(np.mean(p))
    macro_recall = float(np.mean(r))
    macro_f1 = float(np.mean(f1))
    accuracy = float(sum(1 for t, yp in zip(y_true, y_pred) if t == yp) / len(y_true)) if y_true else 0.0

    return {
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'accuracy_pct': accuracy * 100.0,
    }

def calculate_project_similarity(file_path: str, top_k: int):
    """
    Legacy helper for per-project CSVs, adapted to majority metric.

    Returns (project_name, per_test_scores, avg_score)

    per_test_scores: list of 0 or 100 for each test issue in this project,
                     where 100 means >=6/10 neighbors share the same label.
    avg_score: mean of those scores, i.e. percentage of test issues
               whose majority neighbors match their label.
    """
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Warning: Could not find file {file_path}. Skipping.")
        return None

    if 'type' not in df.columns:
        print(f"Warning: 'type' column not found in {file_path}. Skipping.")
        return None

    rows = _per_test_percentages_robust(df, top_k=top_k)
    if not rows:
        print(f"Warning: No valid neighbor blocks found in {file_path}. Skipping.")
        return None

    per_test_scores = [r['pct'] for r in rows]
    avg_score = float(np.mean(per_test_scores)) if per_test_scores else 0.0
    success_count = sum(1 for r in rows if r['pct'] >= 100.0)
    project_name = os.path.basename(file_path).replace('_similarity_results.csv', '')
    metrics = _calc_classification_metrics(rows)

    return {
        'project_name': project_name,
        'per_test_scores': per_test_scores,
        'avg_score': avg_score,
        'num_tests': len(per_test_scores),
        'num_success': success_count,
        'rows': rows,
        'metrics': metrics,
    }

def plot_label_similarities(
    results_dir: str,
    output_path: str,
    combined_filename: str = "all_issues_similarity_results_3k.csv",
    *,
    input_csv: Optional[str] = None,
    top_k: int = 10,
    summary_csv: Optional[str] = None
):
    summary_rows: List[Dict[str, object]] = []

    combined_path = os.path.join(results_dir, combined_filename)
    if input_csv:
        combined_path = input_csv

    if os.path.isfile(combined_path):
        print(f"Detected combined results file: {combined_path}")
        df = pd.read_csv(combined_path)

        rows = _per_test_percentages_robust(df, top_k=top_k)
        if not rows:
            print("No valid test blocks found in the combined file (after robust parsing).")
            return

        # rows is [{'repo': repo, 'pct': 0.0 or 100.0}, ...]
        if any(r['repo'] is not None and not (isinstance(r['repo'], float) and np.isnan(r['repo'])) for r in rows):
            per_repo: Dict[str, List[Dict[str, object]]] = {}
            for r in rows:
                repo = r['repo']
                if repo is None or (isinstance(repo, float) and np.isnan(repo)):
                    repo = "UNKNOWN"
                per_repo.setdefault(repo, []).append(r)

            projects = sorted(per_repo.keys())
            avgs = [
                float(np.mean([entry['pct'] for entry in per_repo[p]])) if per_repo[p] else 0.0
                for p in projects
            ]
            overall = float(np.mean([r['pct'] for r in rows]))

            extra_texts = []
            for project in projects:
                metrics = _calc_classification_metrics(per_repo[project])
                extra_texts.append(f"P={metrics['macro_precision']:.2f}\nR={metrics['macro_recall']:.2f}\nF1={metrics['macro_f1']:.2f}")
                summary_rows.append({
                    'scope': project,
                    'top_k': top_k,
                    'num_tests': len(per_repo[project]),
                    'num_success': sum(1 for entry in per_repo[project] if entry['pct'] >= 100.0),
                    'majority_accuracy_pct': float(np.mean([entry['pct'] for entry in per_repo[project]])) if per_repo[project] else 0.0,
                    'macro_precision': metrics['macro_precision'],
                    'macro_recall': metrics['macro_recall'],
                    'macro_f1': metrics['macro_f1'],
                })

            overall_metrics = _calc_classification_metrics(rows)
            extra_texts.append(f"P={overall_metrics['macro_precision']:.2f}\nR={overall_metrics['macro_recall']:.2f}\nF1={overall_metrics['macro_f1']:.2f}")

            projects_with_overall = projects + ['Overall']
            similarities_with_overall = avgs + [overall]

            _plot_bar(
                projects_with_overall,
                similarities_with_overall,
                "Majority-Agreement Accuracy Per Project and Overall",
                output_path,
                extra_texts=extra_texts
            )

            summary_rows.append({
                'scope': 'Overall',
                'top_k': top_k,
                'num_tests': len(rows),
                'num_success': sum(1 for r in rows if r['pct'] >= 100.0),
                'majority_accuracy_pct': overall,
                'macro_precision': overall_metrics['macro_precision'],
                'macro_recall': overall_metrics['macro_recall'],
                'macro_f1': overall_metrics['macro_f1'],
            })
        else:
            overall = float(np.mean([r['pct'] for r in rows]))
            overall_metrics = _calc_classification_metrics(rows)
            _plot_bar(
                ['Overall'],
                [overall],
                "Majority-Agreement Accuracy (Overall)",
                output_path,
                extra_texts=[f"P={overall_metrics['macro_precision']:.2f}\nR={overall_metrics['macro_recall']:.2f}\nF1={overall_metrics['macro_f1']:.2f}"]
            )
            summary_rows.append({
                'scope': 'Overall',
                'top_k': top_k,
                'num_tests': len(rows),
                'num_success': sum(1 for r in rows if r['pct'] >= 100.0),
                'majority_accuracy_pct': overall,
                'macro_precision': overall_metrics['macro_precision'],
                'macro_recall': overall_metrics['macro_recall'],
                'macro_f1': overall_metrics['macro_f1'],
            })
        if summary_csv and summary_rows:
            summary_path = os.path.abspath(summary_csv)
            os.makedirs(os.path.dirname(summary_path), exist_ok=True)
            pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
            print(f"Summary written to {summary_path}")
        elif summary_csv:
            print("Summary file requested but no rows available to write.")
        print("Vector DB metrics: precision/recall/F1 computed from the majority-vote label of top-k neighbors vs. true test labels (macro-averaged over bug/question/feature).")
        return

    # Fallback to multi-file mode (per-project CSVs like repoX_similarity_results.csv, etc.)
    print("Combined file not found — falling back to per-project CSVs.")
    project_details: List[Dict[str, object]] = []
    for filename in os.listdir(results_dir):
        if filename.endswith("_similarity_results.csv"):
            file_path = os.path.join(results_dir, filename)
            print(f"Processing {filename}...")
            res = calculate_project_similarity(file_path, top_k=top_k)
            if res is None:
                continue
            project_details.append(res)

    if not project_details:
        print("No data to plot. Please ensure result files are in the correct directory and format.")
        return

    projects = [p['project_name'] for p in project_details]
    similarities = [p['avg_score'] for p in project_details]

    overall_average = float(np.mean(similarities)) if similarities else 0.0

    projects_with_overall = projects + ['Overall']
    similarities_with_overall = similarities + [overall_average]

    extra_texts = []
    all_rows = []
    for p in project_details:
        metrics = p['metrics']
        extra_texts.append(f"P={metrics['macro_precision']:.2f}\nR={metrics['macro_recall']:.2f}\nF1={metrics['macro_f1']:.2f}")
        summary_rows.append({
            'scope': p['project_name'],
            'top_k': top_k,
            'num_tests': p['num_tests'],
            'num_success': p['num_success'],
                'majority_accuracy_pct': p['avg_score'],
            'macro_precision': metrics['macro_precision'],
            'macro_recall': metrics['macro_recall'],
            'macro_f1': metrics['macro_f1'],
        })
        all_rows.extend(p['rows'])

    overall_metrics = _calc_classification_metrics(all_rows)
    extra_texts.append(f"P={overall_metrics['macro_precision']:.2f}\nR={overall_metrics['macro_recall']:.2f}\nF1={overall_metrics['macro_f1']:.2f}")

    _plot_bar(
        projects_with_overall,
        similarities_with_overall,
        "Majority-Agreement Accuracy Per Project and Overall",
        output_path,
        extra_texts=extra_texts
    )

    summary_rows.append({
        'scope': 'Overall',
        'top_k': top_k,
        'num_tests': sum(p['num_tests'] for p in project_details),
        'num_success': sum(p['num_success'] for p in project_details),
        'majority_accuracy_pct': overall_average,
        'macro_precision': overall_metrics['macro_precision'],
        'macro_recall': overall_metrics['macro_recall'],
        'macro_f1': overall_metrics['macro_f1'],
    })

    if summary_csv and summary_rows:
        summary_path = os.path.abspath(summary_csv)
        os.makedirs(os.path.dirname(summary_path), exist_ok=True)
        pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
        print(f"Summary written to {summary_path}")
    elif summary_csv:
        print("Summary file requested but no rows available to write.")
    print("Vector DB metrics: precision/recall/F1 computed from the majority-vote label of top-k neighbors vs. true test labels (macro-averaged over bug/question/feature).")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot majority-agreement accuracy for vector similarity results.")
    parser.add_argument('--results_dir', type=str, default='./results',
                        help="Directory containing the similarity result CSV(s).")
    parser.add_argument('--output_file', type=str, default='./results/plots/labels_majority_agreement.png',
                        help="Path to save the output plot image.")
    parser.add_argument('--combined_filename', type=str, default='all_issues_similarity_results_3k.csv',
                        help="Name of the combined results CSV file (if present).")
    parser.add_argument('--input_csv', type=str, default=None,
                        help="Optional explicit path to a single similarity CSV to analyse (overrides --results_dir/--combined_filename).")
    parser.add_argument('--top_k', type=int, default=10,
                        help="Number of neighbor rows expected after each test issue (default: 10).")
    parser.add_argument('--summary_csv', type=str, default=None,
                        help="Optional path to write a summary CSV of majority accuracy values.")
    args = parser.parse_args()

    # Ensure matplotlib is importable
    try:
        import matplotlib
    except ImportError:
        print("Matplotlib is not installed. Please install it by running: pip install matplotlib seaborn")
        exit()

    plot_label_similarities(
        args.results_dir,
        args.output_file,
        args.combined_filename,
        input_csv=args.input_csv,
        top_k=args.top_k,
        summary_csv=args.summary_csv
    )

#!/usr/bin/env python3
import argparse
import hashlib
import re
from typing import List, Dict

import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from util import clean_text

TARGET_LABELS = ["bug", "feature", "question"]

# ----------------- helpers: label col + UID -----------------

def _get_label_col(df: pd.DataFrame) -> str:
    """Return the ground-truth label column name ('labels' preferred, else 'label')."""
    if "labels" in df.columns:
        return "labels"
    if "label" in df.columns:
        return "label"
    raise ValueError("Neither 'labels' nor 'label' column was found in the dataset.")

_whitespace = re.compile(r"\s+")

def _canon(s) -> str:
    return _whitespace.sub(" ", str(s or "")).strip().lower()

def _make_uid_from_row_like(row_like: dict) -> str:
    """
    Build a stable fingerprint from available fields (repo?, created_at?, title, body).
    Works for both train rows and test rows regardless of index alignment.
    """
    parts = []
    for c in ("repo", "created_at", "title", "body"):
        if c in row_like and pd.notna(row_like[c]):
            parts.append(_canon(row_like[c]))
    if not parts:
        # worst case: rely on empty-safe title/body keys
        parts = [_canon(row_like.get("title", "")), _canon(row_like.get("body", ""))]
    key = "||".join(parts)
    return hashlib.md5(key.encode("utf-8")).hexdigest()

def _deduplicate_issues(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """
    Remove rows that have identical title+body pairs (exact string match after NaN fill).
    """
    if df.empty:
        print(f"{dataset_name} dataset is empty; skipping duplicate check.")
        return df

    missing = [c for c in ("title", "body") if c not in df.columns]
    if missing:
        print(f"Cannot run duplicate check for {dataset_name}; missing columns: {missing}")
        return df

    key = (
        df["title"].fillna("").astype(str)
        + "||"
        + df["body"].fillna("").astype(str)
    )
    deduped = df.assign(__dedup_key=key)
    before = len(deduped)
    deduped = deduped.drop_duplicates("__dedup_key", keep="first").drop(columns="__dedup_key")
    removed = before - len(deduped)
    if removed:
        print(f"Removed {removed} duplicate issues from the {dataset_name} dataset (title+body match).")
    else:
        print(f"No duplicate issues detected in the {dataset_name} dataset.")
    return deduped

# ----------------- indexing -----------------

def create_issue_index(df: pd.DataFrame, embedding_model):
    """Creates a FAISS index from a DataFrame of issues (stores doc_index + uid in metadata)."""
    print("Creating FAISS index from training data...")
    df = df.reset_index(drop=True).copy()
    df['text_for_embedding'] = df['title'].fillna('') + ' ' + df['body'].fillna('')
    df['cleaned_text'] = df['text_for_embedding'].apply(clean_text)

    docs_with_ids = df.reset_index()  # has column 'index' = original row index
    # Precompute UID for each row
    docs_with_ids['__uid'] = docs_with_ids.apply(
        lambda r: _make_uid_from_row_like(r),
        axis=1
    )

    documents = [
        Document(
            page_content=row['cleaned_text'],
            metadata={'doc_index': int(row['index']), 'uid': row['__uid']}
        )
        for _, row in docs_with_ids.iterrows()
    ]

    faiss_index = FAISS.from_documents(documents, embedding_model)
    print("FAISS index created successfully.")
    return faiss_index

# ----------------- retrieval -----------------

def _gather_topk_per_label(
    faiss_index: FAISS,
    query_text: str,
    train_df: pd.DataFrame,
    train_labels_lower: List[str],
    test_uid: str,
    same_corpus: bool,
    self_idx: int,
    top_k: int,
    max_multipler: int = 100
) -> Dict[str, List[int]]:
    """
    Retrieve neighbors from FAISS and select the first top_k for each label
    among TARGET_LABELS, preserving similarity order.
    Excludes the test issue via UID (and also by doc_index if same corpus).
    """
    need = {lbl: top_k for lbl in TARGET_LABELS}
    selected: Dict[str, List[int]] = {lbl: [] for lbl in TARGET_LABELS}
    globally_selected = set()

    n_train = len(train_df)
    fetch_k = min(top_k * 10 + 10, n_train)   # start reasonably high
    cap_k = min(top_k * max_multipler, n_train)

    while True:
        raw_results = faiss_index.similarity_search(query_text, k=fetch_k)
        for doc in raw_results:
            di = doc.metadata.get('doc_index')
            uid = doc.metadata.get('uid')

            # Robust self-exclusion: by UID (primary) and also by same index if same corpus
            if uid == test_uid:
                continue
            if same_corpus and di == self_idx:
                continue

            # Label bucket check
            if di is None or di < 0 or di >= n_train:
                continue
            lab = train_labels_lower[di]
            if lab in TARGET_LABELS and len(selected[lab]) < need[lab]:
                if di not in globally_selected:
                    selected[lab].append(di)
                    globally_selected.add(di)

            # Early exit if all buckets satisfied
            if all(len(selected[l]) >= need[l] for l in TARGET_LABELS):
                return selected

        if fetch_k >= cap_k:
            # Return whatever we have
            return selected
        fetch_k = min(int(fetch_k * 1.7), cap_k)

def find_similar_issues(test_df, faiss_index, train_df, top_k=10):
    """
    For each test issue, returns K nearest neighbors **per label** in TARGET_LABELS.
    Output block per test issue:
      - one 'test' row
      - up to K rows with type 'top-K similar bug'
      - up to K rows with type 'top-K similar feature'
      - up to K rows with type 'top-K similar question'
    """
    print(f"Finding top {top_k} per-label similar issues for each test issue...")
    all_results_dfs = []

    label_col = _get_label_col(train_df)
    train_labels_lower = train_df[label_col].astype(str).str.strip().str.lower().tolist()

    # treat "same corpus" loosely: if test and train point to same object, indices align naturally
    same_corpus = (test_df is train_df)

    for idx, test_issue in test_df.iterrows():
        # Build query
        query_text = clean_text(str(test_issue['title']) + ' ' + str(test_issue['body']))
        # Compute test UID for robust self-exclusion
        test_uid = _make_uid_from_row_like(test_issue.to_dict())

        selected = _gather_topk_per_label(
            faiss_index=faiss_index,
            query_text=query_text,
            train_df=train_df,
            train_labels_lower=train_labels_lower,
            test_uid=test_uid,
            same_corpus=same_corpus,
            self_idx=idx,
            top_k=top_k
        )

        # Build output blocks in fixed order
        per_label_blocks = []
        for lbl in TARGET_LABELS:
            picked = selected.get(lbl, [])
            block_df = train_df.iloc[picked].copy() if picked else train_df.iloc[[]].copy()
            block_df['type'] = f'top-{top_k} similar {lbl}'
            per_label_blocks.append(block_df)

        # Test row frame
        test_issue_df = pd.DataFrame([test_issue], columns=test_df.columns)
        test_issue_df['type'] = 'test'

        # Align columns
        all_cols = list(train_df.columns)
        for c in test_df.columns:
            if c not in all_cols:
                all_cols.append(c)
        if 'type' in all_cols:
            all_cols.remove('type')
        all_cols = ['type'] + all_cols

        for c in all_cols:
            if c not in test_issue_df.columns:
                test_issue_df[c] = pd.NA
            for blk in per_label_blocks:
                if c not in blk.columns:
                    blk[c] = pd.NA

        combined_df = pd.concat(
            [test_issue_df[all_cols]] + [blk[all_cols] for blk in per_label_blocks],
            ignore_index=True,
            sort=False
        )
        all_results_dfs.append(combined_df)

    print("Finished finding similar issues.")
    return pd.concat(all_results_dfs, ignore_index=True)

# ----------------- CLI -----------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find similar issues using vector similarity (top-k per label).")
    parser.add_argument('--train_file', type=str, required=True, help="Path to the training CSV file.")
    parser.add_argument('--test_file', type=str, required=True, help="Path to the testing CSV file.")
    parser.add_argument('--output_path', type=str, required=True, help="Path to save the results CSV file.")
    parser.add_argument('--embedding_model_name', type=str, default="sentence-transformers/all-MiniLM-L6-v2",
                        help="Name of the HuggingFace embedding model to use.")
    parser.add_argument('--top_k', type=int, default=10,
                        help="Number of nearest neighbors to retrieve PER LABEL (default: 10).")
    args = parser.parse_args()

    print(f"Loading embedding model: {args.embedding_model_name}")
    embeddings = HuggingFaceEmbeddings(model_name=args.embedding_model_name)

    print(f"Loading training issues from: {args.train_file}")
    train_df = pd.read_csv(args.train_file)
    if train_df.empty:
        print(f"No issues found in training file '{args.train_file}'. Exiting.")
        raise SystemExit(0)
    train_df = _deduplicate_issues(train_df, "training")
    if train_df.empty:
        print(f"No usable issues remain in training file '{args.train_file}' after duplicate removal. Exiting.")
        raise SystemExit(0)
    train_df = train_df.reset_index(drop=True)

    index = create_issue_index(train_df, embeddings)

    print(f"Loading test issues from: {args.test_file}")
    test_df = pd.read_csv(args.test_file)
    if test_df.empty:
        print(f"No issues found in test file '{args.test_file}'. Exiting.")
        raise SystemExit(0)
    test_df = _deduplicate_issues(test_df, "test")
    if test_df.empty:
        print(f"No usable issues remain in test file '{args.test_file}' after duplicate removal. Exiting.")
        raise SystemExit(0)
    test_df = test_df.reset_index(drop=True)

    results_df = find_similar_issues(test_df, index, train_df, top_k=args.top_k)

    print(f"Saving results to: {args.output_path}")
    results_df.to_csv(args.output_path, index=False)
    print("Process complete.")

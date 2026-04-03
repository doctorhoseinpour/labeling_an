import argparse
import hashlib
import re
import os
import torch
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from util import clean_text

_whitespace = re.compile(r"\s+")


def _canon(s) -> str:
    return _whitespace.sub(" ", str(s or "")).strip().lower()


def _make_uid_from_row_like(row_like: dict) -> str:
    parts = []
    for c in ("repo", "created_at", "title", "body"):
        if c in row_like and pd.notna(row_like[c]):
            parts.append(_canon(row_like[c]))
    if not parts:
        parts = [_canon(row_like.get("title", "")), _canon(row_like.get("body", ""))]
    key = "||".join(parts)
    return hashlib.md5(key.encode("utf-8")).hexdigest()


def _deduplicate_issues(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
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
    augmented = df.assign(__dedup_key=key)
    before = len(augmented)
    deduped = augmented.drop_duplicates("__dedup_key", keep="first").drop(columns="__dedup_key")
    removed = before - len(deduped)
    if removed:
        print(f"Removed {removed} duplicate issues from the {dataset_name} dataset (title+body match).")
    else:
        print(f"No duplicate issues detected in the {dataset_name} dataset.")
    return deduped


def create_issue_index(df, embedding_model):
    """Creates a FAISS index from a DataFrame of issues."""
    print("Creating FAISS index from training data (this will only happen once!)...")
    df = df.reset_index(drop=True).copy()
    df['text_for_embedding'] = df['title'].fillna('') + ' ' + df['body'].fillna('')
    df['cleaned_text'] = df['text_for_embedding'].apply(clean_text)
    df['__uid'] = df.apply(lambda r: _make_uid_from_row_like(r), axis=1)

    documents = [
        Document(
            page_content=row['cleaned_text'],
            metadata={'doc_index': idx, 'uid': row['__uid']}
        )
        for idx, row in df.iterrows()
    ]
    faiss_index = FAISS.from_documents(documents, embedding_model)
    print("FAISS index created successfully.")
    return faiss_index


def find_similar_issues(test_df, faiss_index, train_df, top_k=10):
    """Finds top_k similar issues from train_df for each issue in test_df."""
    print(f"Finding top {top_k} similar issues for each test issue...")
    all_results_dfs = []
    same_corpus = (test_df is train_df)

    for idx, test_issue in test_df.iterrows():
        query_text = clean_text(str(test_issue['title']) + ' ' + str(test_issue['body']))
        test_uid = _make_uid_from_row_like(test_issue.to_dict())

        raw_results = faiss_index.similarity_search(query_text, k=top_k + 10)
        filtered_docs = []
        seen_indices = set()

        for doc in raw_results:
            di = doc.metadata.get('doc_index')
            uid = doc.metadata.get('uid')
            if di is None or di < 0:
                continue
            if uid == test_uid:
                continue
            if same_corpus and di == idx:
                continue
            if di in seen_indices:
                continue
            seen_indices.add(di)
            filtered_docs.append(doc)
            if len(filtered_docs) >= top_k:
                break

        similar_doc_indices = [doc.metadata['doc_index'] for doc in filtered_docs]

        similar_issues_df = train_df.iloc[similar_doc_indices].copy()
        similar_issues_df['type'] = f'top-{top_k} similar'

        test_issue_df = pd.DataFrame([test_issue], columns=test_df.columns)
        test_issue_df['type'] = 'test'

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
            if c not in similar_issues_df.columns:
                similar_issues_df[c] = pd.NA

        combined_df = pd.concat(
            [test_issue_df[all_cols], similar_issues_df[all_cols]],
            ignore_index=True, sort=False
        )
        all_results_dfs.append(combined_df)

    print("Finished finding similar issues.")
    return pd.concat(all_results_dfs, ignore_index=True)


if __name__ == "__main__":
    import torch  # Added for GPU tracking

    parser = argparse.ArgumentParser(description="Find similar issues using vector similarity.")
    parser.add_argument('--train_file', type=str, required=True, help="Path to the training CSV file.")
    parser.add_argument('--test_file', type=str, required=True, help="Path to the testing CSV file.")
    parser.add_argument('--output_path', type=str, required=True, help="Path to save the results CSV file.")
    parser.add_argument('--embedding_model_name', type=str, default="sentence-transformers/all-MiniLM-L6-v2",
                        help="Name of the HuggingFace embedding model to use.")
    parser.add_argument('--top_k', type=int, default=10, help="Number of nearest neighbors to retrieve (default: 10).")

    args = parser.parse_args()


    # Helper to print GPU memory
    def print_gpu_peak(stage_name):
        if torch.cuda.is_available():
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            print(f">>> [GPU Stats] Peak memory during {stage_name}: {peak_mb:.2f} MB")
        else:
            print(f">>> [GPU Stats] {stage_name}: CUDA not available, using CPU.")


    # --- NEW CACHING LOGIC ---
    cache_dir = ".faiss_index_cache"
    os.makedirs(cache_dir, exist_ok=True)

    safe_train_name = os.path.basename(args.train_file)
    safe_model_name = args.embedding_model_name.replace("/", "_")
    index_cache_path = os.path.join(cache_dir, f"{safe_train_name}_{safe_model_name}_index")
    # -------------------------

    print(f"Loading embedding model: {args.embedding_model_name}")
    embeddings = HuggingFaceEmbeddings(model_name=args.embedding_model_name)

    print(f"Loading training issues from: {args.train_file}")
    train_df = pd.read_csv(args.train_file)
    if train_df.empty:
        print(f"No issues found in training file '{args.train_file}'. Exiting.")
        exit()
    train_df = _deduplicate_issues(train_df, "training")
    if train_df.empty:
        print(f"No usable issues remain in training file '{args.train_file}' after duplicate removal. Exiting.")
        exit()
    train_df = train_df.reset_index(drop=True)

    # --- CHECK CACHE BEFORE BUILDING ---
    if os.path.exists(index_cache_path):
        print(f"SUCCESS: Found existing FAISS index at {index_cache_path}. Loading from disk...")
        index = FAISS.load_local(index_cache_path, embeddings, allow_dangerous_deserialization=True)
    else:
        print("No cache found. Building the index from scratch...")
        # Reset tracker before indexing
        if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()

        index = create_issue_index(train_df, embeddings)
        print_gpu_peak("INDEXING")  # Print indexing memory

        print(f"Saving newly built index to {index_cache_path} for future runs...")
        index.save_local(index_cache_path)
    # -----------------------------------

    print(f"Loading test issues from: {args.test_file}")
    test_df = pd.read_csv(args.test_file)
    if test_df.empty:
        print(f"No issues found in test file '{args.test_file}'. Exiting.")
        exit()
    test_df = _deduplicate_issues(test_df, "test")
    if test_df.empty:
        print(f"No usable issues remain in test file '{args.test_file}' after duplicate removal. Exiting.")
        exit()
    test_df = test_df.reset_index(drop=True)

    # Reset tracker before retrieval
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()

    results_df = find_similar_issues(test_df, index, train_df, top_k=args.top_k)
    print_gpu_peak("RETRIEVAL")  # Print retrieval memory

    print(f"Saving results to: {args.output_path}")
    results_df.to_csv(args.output_path, index=False)
    print("Process complete.")
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Optional

import pandas as pd
import requests

try:
    from ollama import Client as OllamaClient
except ImportError:  # pragma: no cover - optional dependency
    OllamaClient = None

VALID_LABELS = ["bug", "question", "feature"]

class Logger:
    def __init__(self, enabled: bool = False, file_path: Optional[Path] = None, max_chars: int = 0):
        self.enabled = enabled
        self.file_path = file_path
        self.max_chars = max_chars if (max_chars is not None and max_chars >= 0) else 0
        if file_path:
            Path(file_path).parent.mkdir(parents=True, exist_ok=True)

    def _clip(self, s: str) -> str:
        if not self.max_chars or self.max_chars <= 0:
            return s
        if len(s) <= self.max_chars:
            return s
        return s[: max(1, self.max_chars - 3)] + "..."

    def write(self, text: str) -> None:
        if not (self.enabled or self.file_path):
            return
        if self.enabled:
            print(text)
        if self.file_path:
            with open(self.file_path, "a", encoding="utf-8") as fh:
                fh.write(text + ("\n" if not text.endswith("\n") else ""))

    def header(self, title: str) -> None:
        bar = "=" * len(title)
        self.write(f"\n{title}\n{bar}")

    def block(self, title: str, content: str) -> None:
        self.write(f"\n--- {title} ---\n{self._clip(content)}")

def _ollama_generate(
    prompt: str,
    model: str,
    host: str,
    num_predict: int = 512,
    temperature: float = 0.0,
    timeout: int = 120,
    logger: Optional["Logger"] = None
) -> str:
    def _log(msg: str) -> None:
        if logger:
            logger.block("LLM CALL ERROR", msg)

    def _chat_fallback() -> str:
        url_chat = host.rstrip("/") + "/api/chat"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
            },
        }
        try:
            r_chat = requests.post(url_chat, json=payload, timeout=timeout)
            if r_chat.status_code >= 400:
                _log(f"HTTP {r_chat.status_code} from {url_chat}: {r_chat.text[:400]}")
                return ""
            out_chat = r_chat.json()
            msg = (out_chat.get("message") or {})
            content = (msg.get("content") or "").strip()
            if not content:
                thinking = (msg.get("thinking") or out_chat.get("thinking") or "").strip()
                content = thinking
            if not content:
                _log(f"Empty chat content from {url_chat}: {out_chat}")
            else:
                if logger:
                    logger.block("LLM CALL FALLBACK", "Used /api/chat (content/thinking) because /api/generate returned empty.")
            return content
        except Exception as exc_f:
            _log(f"Local ollama chat failed: {exc_f}")
            return ""

    host_norm = (host or "").strip().lower()
    use_cloud = host_norm.startswith("https://") or (
        host_norm.startswith("http://")
        and "localhost" not in host_norm
        and "127.0.0.1" not in host_norm
    )
    if use_cloud:
        return _ollama_generate_cloud(prompt, model, host, num_predict, temperature, logger)

    url = host.rstrip("/") + "/api/generate"
    data = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }
    try:
        r = requests.post(url, json=data, timeout=timeout)
        if r.status_code >= 400:
            _log(f"HTTP {r.status_code} from {url}: {r.text[:400]}")
            return _chat_fallback()
        out = r.json()
        resp = (out.get("response") or "").strip()
        if not resp:
            resp = (out.get("thinking") or "").strip()
        if not resp:
            _log(f"Empty 'response' from {url}: {out}")
            resp = _chat_fallback()
        return resp
    except Exception as exc:
        _log(f"Local ollama generate failed: {exc}")
        return _chat_fallback()


def _ollama_generate_cloud(
    prompt: str,
    model: str,
    host: str,
    num_predict: int,
    temperature: float,
    logger: Optional["Logger"] = None,
) -> str:
    if OllamaClient is None:
        raise RuntimeError(
            "The 'ollama' Python package is required for cloud-hosted models. "
            "Install it with 'pip install ollama'."
        )

    headers = {}
    api_key = os.environ.get("OLLAMA_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    client = OllamaClient(host=host, headers=headers)
    messages = [{"role": "user", "content": prompt}]

    try:
        response = client.chat(
            model=model,
            messages=messages,
            options={
                "temperature": temperature,
                "num_predict": num_predict,
                "stop": ["\n", "\r\n"],
            },
        )
    except Exception as exc:
        if logger:
            logger.block("LLM CALL ERROR", f"Cloud ollama chat failed: {exc}")
        return ""

    if not response:
        if logger:
            logger.block("LLM CALL ERROR", "Cloud ollama chat returned empty response object")
        return ""
    msg = response.get("message") or {}
    content = (msg.get("content") or "").strip()
    if not content and logger:
        logger.block("LLM CALL ERROR", f"Cloud ollama chat missing content: {response}")
    return content

def _strip_think(s: str) -> str:
    return re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL | re.IGNORECASE)

_CANON_MAP = {
    "enhancement": "feature",
    "feature-request": "feature",
    "feature_request": "feature",
    "feat": "feature",
    "request": "feature",
    "bugfix": "bug",
    "defect": "bug",
    "issue": "bug",
    "fix": "bug",
    "support": "question",
    "howto": "question",
    "help": "question",
    "question?": "question",
}

def _canonicalize(raw: str) -> str:
    if not raw:
        return ""
    tok = raw.strip().split()[0]
    toks = re.findall(r"[A-Za-z0-9_\-]+", tok)
    tok = toks[0] if toks else raw.strip()
    tok_lower = tok.lower().strip("-_ ")

    if tok_lower in VALID_LABELS:
        return tok_lower
    if tok_lower in _CANON_MAP:
        return _CANON_MAP[tok_lower]

    squash = re.sub(r"[^A-Za-z0-9]", "", tok_lower)
    for v in VALID_LABELS:
        if re.sub(r"[^A-Za-z0-9]", "", v) == squash:
            return v
    for k, v in _CANON_MAP.items():
        if re.sub(r"[^A-Za-z0-9]", "", k) == squash:
            return v
    return tok_lower

def _clean_model_output(raw: str, neighbor_labels: List[str]) -> str:
    s = _strip_think(raw)
    cand = _canonicalize(s)
    if cand in VALID_LABELS:
        return cand
    votes = [_canonicalize(x) for x in neighbor_labels]
    votes = [v for v in votes if v in VALID_LABELS]
    if votes:
        winner = sorted(set(votes), key=lambda z: (-votes.count(z), z))[0]
        return winner
    return "feature"

def _shorten(text: str, max_chars: int) -> str:
    if text is None: return ""
    t = re.sub(r"\s+", " ", str(text)).strip()
    if len(t) <= max_chars: return t
    return t[:max(1, max_chars-3)].rstrip() + "..."

def craft_prompt_without_repo(created_at: Optional[str],
                              title: str,
                              body: str,
                              neighbors: List[Dict[str, str]],
                              k: int) -> str:
    title_s = _shorten(title, 160)
    body_s  = _shorten(body, 220)

    examples_text = []
    for i, nb in enumerate(neighbors, 1):
        lab  = str(nb.get("labels","")).strip()
        t_s  = _shorten(nb.get("title",""), 140)
        b_s  = _shorten(nb.get("body",""), 160)
        examples_text.append(f"{i}. [labels={lab}] Title: {t_s}\n   Body: {b_s}")

    labels_hint = ", ".join(VALID_LABELS)
    examples_block = "\n".join(examples_text)
    created_line = f"- Created: {created_at}\n" if (created_at is not None and str(created_at).strip()) else ""
    method_note = (f"(The {k} nearest examples were retrieved from a FAISS vector index built on "
                   "sentence-transformers embeddings over the concatenated title+body text; "
                   "they are the top-k by cosine similarity within the corpus.)")

    instruction = f"""You are a GitHub issue labeler. Given a TARGET issue and {k} LABELED EXAMPLES,
choose the single best label.

RULES (important):
- Allowed labels: {labels_hint}.
- Output EXACTLY ONE WORD (the label). No quotes, no punctuation, no newlines, no extra text.
- Do NOT include any chain-of-thought. Just the label.

TARGET ISSUE:
{created_line}- Title: {title_s}
- Body: {body_s}

TOP {k} NEAREST EXAMPLES (labeled) {method_note}
{examples_block}

Now, output ONLY the label (one word).
"""
    return instruction.strip()

def _ensure_labels_column(df: pd.DataFrame) -> pd.DataFrame:
    """Guarantee a 'labels' column exists (alias from 'label' if needed)."""
    if "labels" in df.columns:
        return df
    if "label" in df.columns:
        df = df.copy()
        df["labels"] = df["label"]
        return df
    raise ValueError(f"CSV missing label column. Expected 'labels' or 'label'. Got: {list(df.columns)}")

@dataclass
class TestBlock:
    repo: Optional[str]
    created_at: Optional[str]
    title: str
    body: str
    neighbor_labels: List[str]
    neighbors: List[Dict[str, str]]

def iter_blocks(df: pd.DataFrame, k: int) -> List[TestBlock]:
    """
    Parse blocks: each 'test' row followed by neighbor rows until next 'test' (or EOF).
    Take the first k neighbors for the prompt. Works with/without repo/created_at.
    Accepts 'labels' or 'label' (normalized to 'labels').
    """
    df = _ensure_labels_column(df)

    need_cols = ["type", "labels", "title", "body"]
    for c in need_cols:
        if c not in df.columns:
            raise ValueError(f"CSV missing required column '{c}'. Found: {list(df.columns)}")

    has_repo = "repo" in df.columns
    has_created = "created_at" in df.columns

    blocks: List[TestBlock] = []
    i = 0
    n = len(df)
    while i < n:
        row = df.iloc[i]
        t = str(row["type"]).strip().lower()
        if "test" not in t:
            i += 1
            continue

        neigh_rows = []
        j = i + 1
        while j < n:
            t2 = str(df.iloc[j]["type"]).strip().lower()
            if "test" in t2:
                break
            neigh_rows.append(df.iloc[j])
            j += 1

        neigh_rows = neigh_rows[:k]
        if len(neigh_rows) > 0:
            neighbors = [{
                "labels": str(r["labels"]),
                "title":  str(r["title"]),
                "body":   str(r["body"]),
            } for r in neigh_rows]
            neighbor_labels = [str(r["labels"]) for r in neigh_rows]

            blocks.append(TestBlock(
                repo=str(row["repo"]) if has_repo else None,
                created_at=str(row["created_at"]) if has_created else None,
                title=str(row["title"]),
                body=str(row["body"]),
                neighbor_labels=neighbor_labels,
                neighbors=neighbors,
            ))
        i = j
    return blocks

def run(similarity_glob: str,
        combined_file: str,
        output_csv: Path,
        model: str,
        host: str,
        logger: Logger,
        k: int,
        num_predict: int = 512,
        sleep: float = 0.0,
        max_blocks: Optional[int] = None,
        log_model_name: Optional[str] = None) -> Path:

    files = sorted(glob.glob(similarity_glob)) if similarity_glob else []
    if not files:
        if combined_file and os.path.isfile(combined_file):
            files = [combined_file]
        else:
            fallback = f"code/results/all_issues_similarity_results_topk{k}.csv"
            if os.path.isfile(fallback):
                files = [fallback]

    if not files:
        raise SystemExit(f"No similarity CSVs found. Checked glob '{similarity_glob}', "
                         f"explicit '{combined_file}', and default topk path for k={k}.")

    total_blocks = 0
    for f in files:
        try:
            df_pre = pd.read_csv(f)
            df_pre = _ensure_labels_column(df_pre)
            total_blocks += max(1, len(iter_blocks(df_pre, k)))
        except Exception:
            pass

    rows_all: List[Dict[str, str]] = []
    processed = 0
    model_label = log_model_name or model
    print(f"[LLM] Labeling (top-k={k}) with model={model_label} host={host}")

    for f in files:
        try:
            df = pd.read_csv(f)
            df = _ensure_labels_column(df)
        except Exception as e:
            print(f"[WARN] Skipping {f}: {e}", file=sys.stderr)
            continue

        blocks = iter_blocks(df, k=k)
        if not blocks and len(df) >= (1 + k):
            head = df.iloc[0]
            neighs = df.iloc[1:1+k]
            neighbors = [{"labels": str(r["labels"]), "title": str(r["title"]), "body": str(r["body"])}
                         for _, r in neighs.iterrows()]
            neighbor_labels = [str(r["labels"]) for _, r in neighs.iterrows()]
            blocks = [TestBlock(
                repo=str(head["repo"]) if "repo" in df.columns else None,
                created_at=str(head["created_at"]) if "created_at" in df.columns else None,
                title=str(head["title"]),
                body=str(head["body"]),
                neighbor_labels=neighbor_labels,
                neighbors=neighbors
            )]

        for blk in blocks:
            processed += 1
            prompt = craft_prompt_without_repo(blk.created_at, blk.title, blk.body, blk.neighbors, k=k)

            logger.header(f"Issue {processed}/{total_blocks} • model={model_label} • (repo hidden) • {blk.created_at or 'created_at: n/a'} • topk={k}")
            logger.block("PROMPT", prompt)

            raw = _ollama_generate(
                prompt=prompt,
                model=model,
                host=host,
                num_predict=num_predict,
                temperature=0.0,
                logger=logger,
            )
            pred = _clean_model_output(raw, neighbor_labels=blk.neighbor_labels)

            logger.block("RAW RESPONSE", raw if raw else "(empty)")
            logger.block("CLEANED ONE-WORD LABEL", pred)

            row_out = {
                "title": blk.title,
                "body": blk.body,
                "predicted_label": pred,
            }
            if blk.repo is not None:
                row_out["repo"] = blk.repo
            if blk.created_at is not None:
                row_out["created_at"] = blk.created_at

            rows_all.append(row_out)

            if sleep > 0:
                time.sleep(sleep)
            if max_blocks is not None and processed >= max_blocks:
                break
        if max_blocks is not None and processed >= max_blocks:
            break

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    cols = []
    has_repo_any = any("repo" in r for r in rows_all)
    has_created_any = any("created_at" in r for r in rows_all)
    if has_repo_any: cols.append("repo")
    if has_created_any: cols.append("created_at")
    cols += ["title", "body", "predicted_label"]

    pd.DataFrame(rows_all)[cols].to_csv(output_csv, index=False)
    return output_csv

def parse_args():
    p = argparse.ArgumentParser(description="Top-k similar issues → LLM labeler WITHOUT sending repo in the prompt (accepts 'labels' or 'label').")
    p.add_argument("--top_k", type=int, default=10, help="Number of neighbor examples to read from each block and send to LLM.")
    p.add_argument("--similarity_glob", type=str, default="",
                   help="Glob for similarity CSVs (legacy multi-file). If none found, falls back to --combined_file or default topk path.")
    p.add_argument("--combined_file", type=str, default="",
                   help="Path to a single combined results CSV (e.g., code/results/all_issues_similarity_results_topk5.csv).")
    p.add_argument("--output_csv", type=str, default="",
                   help="Path to write predictions CSV. If empty, defaults to code/results/predictions/llm_predictions_topk{K}.csv")
    p.add_argument("--model", type=str, default="deepseek-r1:8b", help="Ollama model name.")
    p.add_argument("--host", type=str, default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
                   help="Ollama host URL.")
    p.add_argument("--sleep", type=float, default=0.0, help="Sleep seconds between LLM calls (rate limiting).")
    p.add_argument("--max_blocks", type=int, default=None, help="Debug: process only first N test issues across all files.")
    p.add_argument("--verbose", action="store_true", help="Print each prompt and model answer to terminal.")
    p.add_argument("--log_file", type=str, default=None, help="Optional path to append the same verbose output to a file.")
    p.add_argument("--max_print_chars", type=int, default=0, help="Limit printed prompt/response characters (0 = unlimited).")
    p.add_argument("--log_model_name", type=str, default=None, help="Optional label to print for the model in logs.")
    p.add_argument("--num_predict", type=int, default=512, help="Number of tokens to request from the model.")
    return p.parse_args()

def main():
    args = parse_args()
    if not args.combined_file:
        args.combined_file = f"code/results/all_issues_similarity_results_topk{args.top_k}.csv"
    if not args.output_csv:
        args.output_csv = f"code/results/predictions/llm_predictions_topk{args.top_k}.csv"

    logger = Logger(enabled=args.verbose, file_path=Path(args.log_file) if args.log_file else None, max_chars=args.max_print_chars)
    out_path = run(similarity_glob=args.similarity_glob,
                   combined_file=args.combined_file,
                   output_csv=Path(args.output_csv),
                   model=args.model,
                   host=args.host,
                   num_predict=args.num_predict,
                   logger=logger,
                   k=args.top_k,
                   sleep=args.sleep,
                   max_blocks=args.max_blocks,
                   log_model_name=args.log_model_name)
    print(f"\nWrote predictions to: {out_path}")

if __name__ == "__main__":
    main()

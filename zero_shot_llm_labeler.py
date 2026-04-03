#!/usr/bin/env python3
from __future__ import annotations

import argparse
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
    logger: Optional["Logger"] = None,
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
            # Some models (e.g., deepseek-r1) may put text into a 'thinking' field instead.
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

    headers: Dict[str, str] = {}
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


def _extract_label_from_text(raw: str) -> Optional[str]:
    if not raw:
        return None
    s = raw.lower()
    hits = {lab for lab in VALID_LABELS if re.search(rf"\b{lab}\b", s)}
    if len(hits) == 1:
        return next(iter(hits))
    return None


def _heuristic_from_text(title: str, body: str) -> Optional[str]:
    text = f"{title or ''}\n{body or ''}".lower()

    bug_kw = [
        "error",
        "exception",
        "stack trace",
        "stacktrace",
        "crash",
        "fail",
        "failing",
        "doesn't work",
        "cannot",
        "can't",
        "bug",
        "broken",
        "regression",
        "hang",
        "freeze",
    ]
    qst_kw = [
        "how do",
        "how can",
        "how to",
        "what is",
        "why does",
        "is it possible",
        "help",
        "?",
    ]
    feat_kw = [
        "feature",
        "request",
        "enhancement",
        "would be nice",
        "support for",
        "add ",
        "implement",
        "proposal",
        "suggest",
        "upgrade",
        "improve",
    ]

    def any_in(kws: List[str]) -> bool:
        return any(k in text for k in kws)

    if any_in(qst_kw):
        return "question"
    if any_in(bug_kw):
        return "bug"
    if any_in(feat_kw):
        return "feature"
    return None


def _clean_model_output(raw: str, title: str = "", body: str = "") -> str:
    s = _strip_think(raw)

    word_pick = _extract_label_from_text(s)
    if word_pick in VALID_LABELS:
        return word_pick

    cand = _canonicalize(s)
    if cand in VALID_LABELS:
        return cand

    heur = _heuristic_from_text(title, body)
    if heur in VALID_LABELS:
        return heur

    return "feature"


def _shorten(text: str, max_chars: int) -> str:
    if text is None:
        return ""
    t = re.sub(r"\s+", " ", str(text)).strip()
    if len(t) <= max_chars:
        return t
    return t[:max(1, max_chars - 3)].rstrip() + "..."


def craft_prompt(created_at: Optional[str], title: str, body: str) -> str:
    title_s = _shorten(title, 200)
    body_s = _shorten(body, 500)
    created_line = f"- Created: {created_at}\n" if created_at else ""
    labels_hint = ", ".join(VALID_LABELS)

    return f"""You are a GitHub issue triage assistant. Read the issue details and select the most appropriate label.

RULES:
- Allowed labels: {labels_hint}.
- Respond with EXACTLY ONE WORD (the label). No extra text.
- Do not output chain-of-thought.

ISSUE DETAILS:
{created_line}- Title: {title_s}
- Body: {body_s}

Now output only the label."""


@dataclass
class IssueRow:
    repo: Optional[str]
    created_at: Optional[str]
    title: str
    body: str


def iter_issues(df: pd.DataFrame) -> List[IssueRow]:
    required = ["title", "body"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Input CSV missing required column '{c}'.")

    has_repo = "repo" in df.columns
    has_created = "created_at" in df.columns

    issues: List[IssueRow] = []
    for _, row in df.iterrows():
        issues.append(
            IssueRow(
                repo=str(row["repo"]) if has_repo and pd.notna(row["repo"]) else None,
                created_at=str(row["created_at"]) if has_created and pd.notna(row["created_at"]) else None,
                title=str(row["title"]),
                body=str(row["body"]),
            )
        )
    return issues


def run_zero_shot(
    input_csv: Path,
    output_csv: Path,
    model: str,
    host: str,
    logger: Logger,
    num_predict: int = 512,
    sleep: float = 0.0,
    max_issues: Optional[int] = None,
    log_model_name: Optional[str] = None,
) -> Path:
    df = pd.read_csv(input_csv)
    if df.empty:
        raise SystemExit(f"No rows found in input CSV: {input_csv}")

    issues = iter_issues(df)
    rows_out: List[Dict[str, str]] = []
    processed = 0
    model_label = log_model_name or model
    print(f"[LLM] Zero-shot labeling with model={model_label} host={host}")

    for idx, issue in enumerate(issues, start=1):
        if max_issues is not None and processed >= max_issues:
            break

        prompt = craft_prompt(issue.created_at, issue.title, issue.body)
        logger.header(f"Issue {idx}/{len(issues)} • model={model_label} • {issue.created_at or 'created_at: n/a'}")
        logger.block("PROMPT", prompt)

        raw = _ollama_generate(
            prompt=prompt,
            model=model,
            host=host,
            num_predict=num_predict,
            temperature=0.0,
            logger=logger,
        )
        pred = _clean_model_output(raw, title=issue.title, body=issue.body)

        logger.block("RAW RESPONSE", raw if raw else "(empty)")
        logger.block("CLEANED ONE-WORD LABEL", pred)

        row_out = {
            "title": issue.title,
            "body": issue.body,
            "predicted_label": pred,
        }
        if issue.repo is not None:
            row_out["repo"] = issue.repo
        if issue.created_at is not None:
            row_out["created_at"] = issue.created_at

        rows_out.append(row_out)
        processed += 1

        if sleep > 0:
            time.sleep(sleep)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = []
    if any("repo" in r for r in rows_out):
        cols.append("repo")
    if any("created_at" in r for r in rows_out):
        cols.append("created_at")
    cols += ["title", "body", "predicted_label"]

    pd.DataFrame(rows_out)[cols].to_csv(output_csv, index=False)
    return output_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-shot LLM labeler (no retrieved neighbors).")
    parser.add_argument("--input_csv", type=str, required=True, help="CSV file containing issues to label.")
    parser.add_argument("--output_csv", type=str, required=True, help="Path to write predictions CSV.")
    parser.add_argument("--model", type=str, default="deepseek-r1:8b", help="Ollama model name.")
    parser.add_argument("--host", type=str, default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
                        help="Ollama host URL.")
    parser.add_argument("--sleep", type=float, default=0.0, help="Sleep seconds between requests.")
    parser.add_argument("--max_issues", type=int, default=None, help="Process only first N issues.")
    parser.add_argument("--verbose", action="store_true", help="Print prompts/responses.")
    parser.add_argument("--log_file", type=str, default=None, help="Optional log file to mirror verbose output.")
    parser.add_argument("--max_print_chars", type=int, default=0, help="Limit logged characters (0 = unlimited).")
    parser.add_argument("--log_model_name", type=str, default=None, help="Optional label to show in logs for the model.")
    parser.add_argument("--num_predict", type=int, default=512, help="Number of tokens to request from the model.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = Logger(
        enabled=args.verbose,
        file_path=Path(args.log_file) if args.log_file else None,
        max_chars=args.max_print_chars,
    )
    input_path = Path(args.input_csv)
    output_path = Path(args.output_csv)
    run_zero_shot(
        input_csv=input_path,
        output_csv=output_path,
        model=args.model,
        host=args.host,
        num_predict=args.num_predict,
        logger=logger,
        sleep=args.sleep,
        max_issues=args.max_issues,
        log_model_name=args.log_model_name,
    )
    print(f"Wrote zero-shot predictions to: {output_path}")


if __name__ == "__main__":
    main()

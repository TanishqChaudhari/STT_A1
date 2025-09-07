#!/usr/bin/env python3
"""
extract_diffs_and_llm_fixed.py

Produces diff_analysis.csv with these columns per file:
  commit_hash, commit_message, filename,
  source_before_path, source_after_path,
  source_before, source_after,
  diff, llm_inferred_message, rectified_message

By default the script EMBEDS the full source text into the CSV. Use --no-embed
to only include file paths in the CSV (keeps CSV small).

Usage (example):
  python extract_diffs_and_llm_fixed.py \
    --repo-dir "/path/to/repo" \
    --commit-csv "/path/to/bug_fix_commits.csv" \
    --out-dir "/path/to/output" \
    --model-id "mamiksik/CommitPredictorT5"

To skip LLM inference:
  add --no-llm

To avoid embedding source text in CSV:
  add --no-embed

Dependencies:
  pip install pydriller
  if using LLM: pip install transformers torch
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import logging
import os
import re
import sys
from typing import List, Optional

from pydriller import Repository
import torch

# Try to import transformers only if user requests LLM
try:
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False

CSV_FIELDS = [
    "commit_hash",
    "commit_message",
    "filename",
    "source_before_path",
    "source_after_path",
    "source_before",
    "source_after",
    "diff",
    "llm_inferred_message",
    "rectified_message",
]

GENERIC = re.compile(r"\b(update|change|modify|misc|stuff|minor|some|necessary)\b", re.I)
ACTION = re.compile(r"\b(fix|resolve|handle|prevent|patch|correct|sanitize)\b", re.I)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("extract_diffs_fixed")


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()


def load_commit_hashes_from_csv(csv_path: str) -> List[str]:
    """Read commit hashes from a CSV. Supports common header names."""
    hashes = []
    with open(csv_path, newline="", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f)
        fields = [c.lower() for c in (r.fieldnames or [])]
        candidate_cols = []
        for cand in ("hash", "commit_hash", "commit", "#"):
            for c in r.fieldnames or []:
                if c.lower() == cand:
                    candidate_cols.append(c)
        # if no candidates found, use the first column
        for row in r:
            val = None
            for c in candidate_cols:
                val = row.get(c)
                if val:
                    break
            if not val:
                # fallback heuristics
                for key in ("hash", "commit_hash", "commit", "#"):
                    if key in row and row[key]:
                        val = row[key]
                        break
            if not val and r.fieldnames:
                val = row.get(r.fieldnames[0])
            if val:
                hashes.append(val.strip())
    return hashes


def safe_filename_component(s: str) -> str:
    if not s:
        return "<empty>"
    s = s.replace(os.sep, "__").replace("/", "__").replace(" ", "_")
    s = re.sub(r"[^0-9A-Za-z._-]", "", s)
    return s[:200]


def save_source_text(out_dir: str, commit_hash: str, filename: str, suffix: str, text: str) -> str:
    folder = os.path.join(out_dir, "code", commit_hash)
    os.makedirs(folder, exist_ok=True)
    safe_name = safe_filename_component(filename)
    out_path = os.path.join(folder, f"{safe_name}__{suffix}.txt")
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text or "")
    except Exception:
        with open(out_path, "w", encoding="latin-1", errors="ignore") as f:
            f.write(text or "")
    return out_path


class LLMWrapper:
    def __init__(self, model_id: str, device: Optional[str] = None, cache_path: Optional[str] = None):
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cache_path = cache_path or "./llm_cache.json"
        self.cache = {}
        if os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    self.cache = json.load(f)
            except Exception:
                self.cache = {}
        self.tokenizer = None
        self.model = None
        self._loaded = False

    def ensure_loaded(self):
        if self._loaded:
            return
        if not TRANSFORMERS_AVAILABLE:
            raise RuntimeError("transformers not installed. Install transformers to use LLM.")
        logger.info("Loading LLM model %s to device %s", self.model_id, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id)
        try:
            self.model.to(self.device)
        except Exception:
            logger.warning("Could not move model to device %s; continuing", self.device)
        self._loaded = True

    def _truncate_diff(self, diff: str, max_chars: int = 3000) -> str:
        if not diff:
            return ""
        diff = diff.strip()
        if len(diff) <= max_chars:
            return diff
        head = diff[:1500]
        tail = diff[-1400:]
        return head + "\n\n...<SNIP>...\n\n" + tail

    def generate(self, diff: str, max_tokens: int = 64) -> str:
        if not diff:
            return ""
        key = sha256_hex(diff)
        if key in self.cache:
            return self.cache[key]
        self.ensure_loaded()
        truncated = self._truncate_diff(diff)
        try:
            enc = self.tokenizer(truncated, return_tensors="pt", truncation=True, max_length=2048).to(self.device)
            torch.manual_seed(42)
            with torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=max_tokens, num_beams=4, early_stopping=True)
            msg = self.tokenizer.decode(out[0], skip_special_tokens=True).strip()
        except Exception as e:
            logger.exception("LLM generation failed: %s", e)
            msg = ""
        # cache result
        try:
            self.cache[key] = msg
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
        return msg


def choose_message(dev_msg: str, llm_msg: str, threshold: int = 10) -> str:
    d = (dev_msg or "").strip()
    l = (llm_msg or "").strip()
    d_len, l_len = len(d.split()), len(l.split())
    if d_len < 3 and l_len < 3:
        return "rectify"
    if d and GENERIC.search(d) and not ACTION.search(d):
        return "rectify"
    if d_len >= threshold and d_len >= l_len:
        return "dev"
    if l_len >= threshold and l_len > d_len:
        return "llm"
    if ACTION.search(d) and not ACTION.search(l):
        return "dev"
    if ACTION.search(l) and not ACTION.search(d):
        return "llm"
    if d_len > l_len and d_len > 3:
        return "dev"
    if l_len > 3:
        return "llm"
    return "rectify"


def extract(commit_csv: str, repo_dir: str, out_dir: str, model_id: Optional[str], use_llm: bool, llm_cache_path: Optional[str], embed_source: bool):
    os.makedirs(out_dir, exist_ok=True)
    diff_csv = os.path.join(out_dir, "diff_analysis.csv")

    logger.info("Reading commit list from %s", commit_csv)
    commit_hashes = load_commit_hashes_from_csv(commit_csv)
    commit_set = set(commit_hashes)
    logger.info("Loaded %d hashes (unique %d)", len(commit_hashes), len(commit_set))

    llm = None
    if use_llm:
        if not model_id:
            raise ValueError("model_id required when use_llm=True")
        llm = LLMWrapper(model_id=model_id, cache_path=llm_cache_path)

    total_files = 0
    dev_keep = llm_keep = rect_keep = 0
    skipped_no_source = 0

    try:
        csv.field_size_limit(10**8)
    except Exception:
        pass

    with open(diff_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, quoting=csv.QUOTE_ALL)
        writer.writeheader()

        for commit in Repository(repo_dir).traverse_commits():
            ch = commit.hash
            if ch not in commit_set:
                continue
            dev_msg = commit.msg or ""
            try:
                modified_files = getattr(commit, "modified_files", [])
            except Exception:
                modified_files = []

            for mf in modified_files:
                total_files += 1
                fname = getattr(mf, "new_path", None) or getattr(mf, "old_path", None) or ""
                before = getattr(mf, "source_code_before", None) or ""
                after = getattr(mf, "source_code", None) or ""
                diff = getattr(mf, "diff", None) or ""

                if not before and not after:
                    skipped_no_source += 1

                before_path = save_source_text(out_dir, ch, fname, "before", before)
                after_path = save_source_text(out_dir, ch, fname, "after", after)

                llm_msg = ""
                if use_llm and diff:
                    try:
                        llm_msg = llm.generate(diff)
                    except Exception as e:
                        logger.warning("LLM failed for commit %s file %s: %s", ch, fname, e)
                        llm_msg = ""

                decision = choose_message(dev_msg, llm_msg)
                if decision == "dev":
                    rect_msg = dev_msg
                    dev_keep += 1
                elif decision == "llm":
                    rect_msg = llm_msg
                    llm_keep += 1
                else:
                    if dev_msg and llm_msg:
                        rect_msg = f"{dev_msg}; {llm_msg}"
                    else:
                        rect_msg = dev_msg or llm_msg
                    rect_keep += 1

                row = {
                    "commit_hash": ch,
                    "commit_message": dev_msg,
                    "filename": fname,
                    "source_before_path": before_path,
                    "source_after_path": after_path,
                    "diff": diff,
                    "llm_inferred_message": llm_msg,
                    "rectified_message": rect_msg,
                }
                if embed_source:
                    row["source_before"] = before
                    row["source_after"] = after
                else:
                    row["source_before"] = ""
                    row["source_after"] = ""

                writer.writerow(row)

    total_rectified = dev_keep + llm_keep + rect_keep if (dev_keep + llm_keep + rect_keep) > 0 else 1
    logger.info("Wrote CSV: %s", diff_csv)
    logger.info("Total files processed: %d (skipped missing source: %d)", total_files, skipped_no_source)
    logger.info("Dev chosen: %d (%.2f%%)", dev_keep, dev_keep / total_rectified * 100)
    logger.info("LLM chosen: %d (%.2f%%)", llm_keep, llm_keep / total_rectified * 100)
    logger.info("Rectified combined: %d (%.2f%%)", rect_keep, rect_keep / total_rectified * 100)


def parse_args():
    p = argparse.ArgumentParser(description="Extract per-file diffs and optional LLM inferred messages")
    p.add_argument("--repo-dir", required=True, help="Path to local git repository")
    p.add_argument("--commit-csv", required=True, help="CSV listing commits to analyze")
    p.add_argument("--out-dir", default="./lab2_output", help="Directory to write outputs")
    p.add_argument("--model-id", default="mamiksik/CommitPredictorT5", help="HF model id for commit inference")
    p.add_argument("--no-llm", dest="no_llm", action="store_true", help="Do not call the LLM")
    p.add_argument("--llm-cache-path", default="./llm_cache.json", help="Path to store LLM cache")
    p.add_argument("--no-embed", dest="no_embed", action="store_true", help="Do not embed full source text into CSV")
    return p.parse_args()


def main():
    args = parse_args()
    use_llm = not args.no_llm
    if use_llm and not TRANSFORMERS_AVAILABLE:
        logger.error("transformers package not available. Install transformers or run with --no-llm")
        sys.exit(1)
    extract(args.commit_csv, args.repo_dir, args.out_dir, args.model_id, use_llm, args.llm_cache_path, embed_source=not args.no_embed)


if __name__ == "__main__":
    main()

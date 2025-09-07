#!/usr/bin/env python3
"""
lab3_metrics_with_lizard_and_codebert.py

Full end-to-end script that:
- Reads a Lab2 diff CSV (with either embedded source_before/source_after or source_before_path/source_after_path)
- Computes structural metrics per file:
    - Maintainability Index (MI) for Python files using radon
    - Cyclomatic Complexity (CC) and LOC using lizard (multi-language)
- Computes change magnitudes:
    - Semantic similarity (CodeBERT embeddings + cosine similarity)
    - Token similarity (SacreBLEU sentence_bleu -> 0..1)
- Classifies each file fix as Major/Minor based on thresholds
- Writes annotated CSV with MI_*/CC_*/LOC_* and similarity/class columns

Requirements:
    pip install pandas tqdm radon lizard transformers torch sacrebleu

Usage:
    python lab3_metrics_with_lizard_and_codebert.py \
      --input "/path/to/diff_analysis.csv" \
      --output "/path/to/diff_analysis_lab3_metrics.csv"

Defaults:
    input: /Users/tanishqchaudhari/Desktop/STT/CODE/lab2_output/diff_analysis.csv

"""
from __future__ import annotations
import argparse
import csv
import math
import os
import sys
import tempfile
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

# radon (for MI on Python)
try:
    from radon.metrics import mi_visit
except Exception as e:
    mi_visit = None

# lizard (for CC & LOC multi-language)
try:
    import lizard
except Exception as e:
    lizard = None

# transformers (CodeBERT) and torch
try:
    import torch
    from transformers import AutoTokenizer, AutoModel
except Exception:
    torch = None
    AutoTokenizer = None
    AutoModel = None

# sacrebleu
try:
    import sacrebleu
except Exception:
    sacrebleu = None


def detect_source_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    """
    Return (src_before_col, src_after_col, src_before_path_col, src_after_path_col)
    Any of them may be None if not present.
    """
    cols = [c.lower() for c in df.columns]
    src_before = None
    src_after = None
    src_before_path = None
    src_after_path = None
    for c in df.columns:
        lc = c.lower()
        if any(k in lc for k in ("source_before", "source code (before)", "before")) and "path" not in lc:
            if src_before is None:
                src_before = c
        if any(k in lc for k in ("source_after", "source code (current)", "after", "source_current")) and "path" not in lc:
            if src_after is None:
                src_after = c
        if "source_before_path" in lc or ("before" in lc and "path" in lc):
            if src_before_path is None:
                src_before_path = c
        if "source_after_path" in lc or ("after" in lc and "path" in lc):
            if src_after_path is None:
                src_after_path = c
    # also allow names like source_before_path and source_after_path explicit
    if src_before is None:
        for c in df.columns:
            if c.lower() == "source_before":
                src_before = c
    if src_after is None:
        for c in df.columns:
            if c.lower() == "source_after" or c.lower() == "source_current":
                src_after = c
    return src_before, src_after, src_before_path, src_after_path


def read_source_from_path(path: str) -> str:
    if not isinstance(path, str) or not path:
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception:
        try:
            with open(path, "r", encoding="latin-1", errors="ignore") as f:
                return f.read()
        except Exception:
            return ""


def is_python_filename(filename: str) -> bool:
    try:
        return os.path.splitext(filename or "")[1].lower() == ".py"
    except Exception:
        return False


def compute_mi_radon(code):
    """Compute maintainability index using radon."""
    if not isinstance(code, str):
        return math.nan  # or raise ValueError depending on your needs
    if not code.strip():
        return math.nan
    try:
        return float(mi_visit(code, True))
    except Exception:
        return math.nan


def compute_cc_loc_lizard(code: str, filename: str = "") -> Tuple[Optional[float], Optional[int]]:
    """
    Uses lizard to compute cyclomatic complexity sum and nloc (non-comment lines).
    Writes code to a temporary file with a suffix based on the filename extension so lizard recognizes language.
    Returns (cc_sum, nloc) or (nan, nan) if lizard not available / error.
    """
    if not lizard:
        return math.nan, math.nan
    if not isinstance(code, str) or not code.strip():
        return math.nan, math.nan
    # derive suffix
    ext = os.path.splitext(filename or "")[1]
    if not ext:
        # guess .txt
        ext = ".txt"
    try:
        tf = tempfile.NamedTemporaryFile(mode="w", suffix=ext, delete=False, encoding="utf-8", errors="ignore")
        tf_name = tf.name
        tf.write(code)
        tf.close()
        analysis = lizard.analyze_file(tf_name)
        # analysis is FileInformation, .nloc is file-level non-comment lines
        # functions in analysis.function_list
        cc_sum = 0
        if hasattr(analysis, "function_list") and analysis.function_list:
            cc_sum = sum(getattr(f, "cyclomatic_complexity", 0) for f in analysis.function_list)
        else:
            # fallback: if file-level cc present
            cc_sum = getattr(analysis, "cyclomatic_complexity", 0) or 0
        nloc = getattr(analysis, "nloc", None)
        try:
            nloc_int = int(nloc) if nloc is not None else math.nan
        except Exception:
            nloc_int = math.nan
    except Exception:
        cc_sum = math.nan
        nloc_int = math.nan
    finally:
        try:
            os.remove(tf_name)
        except Exception:
            pass
    return float(cc_sum if cc_sum is not None else math.nan), (int(nloc_int) if not math.isnan(nloc_int) else math.nan)


class CodeBERTEmbedder:
    def __init__(self, model_name: str = "microsoft/codebert-base", device: Optional[str] = None):
        if AutoTokenizer is None or AutoModel is None or torch is None:
            raise RuntimeError("transformers and torch are required for semantic embeddings. Install them or run with --no-semantic.")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def embed(self, code: str, max_length: int = 512):
        if not code or not code.strip():
            return None
        inputs = self.tokenizer(code, return_tensors="pt", truncation=True, max_length=max_length)
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        with torch.no_grad():
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden = out.last_hidden_state  # (1, seq_len, hidden)
            attn = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
            summed = torch.sum(last_hidden * attn, 1)
            summed_mask = torch.clamp(attn.sum(1), min=1e-9)
            mean_pooled = (summed / summed_mask).squeeze().cpu().numpy()
            return mean_pooled


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None:
        return math.nan
    if np.all(np.isclose(a, 0)) or np.all(np.isclose(b, 0)):
        return 0.0
    num = float(np.dot(a, b))
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    if den == 0:
        return 0.0
    return max(min(num / den, 1.0), -1.0)


def token_similarity_bleu(ref: str, hyp: str) -> float:
    if sacrebleu is None:
        return math.nan
    if not ref or not hyp:
        return math.nan
    try:
        bleu = sacrebleu.sentence_bleu(hyp, [ref])
        return float(bleu.score / 100.0)
    except Exception:
        return math.nan


def classify_by_threshold(value: float, threshold: float, greater_equal_is_minor: bool = True) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "UNKNOWN"
    if greater_equal_is_minor:
        return "Minor" if value >= threshold else "Major"
    else:
        return "Minor" if value <= threshold else "Major"


def compute_baseline_stats(df: pd.DataFrame) -> None:
    commit_col = None
    for c in df.columns:
        if "hash" in c.lower() or "commit" in c.lower():
            commit_col = c
            break
    total_commits = df[commit_col].nunique() if commit_col else None
    avg_files_per_commit = df.groupby(commit_col).size().mean() if commit_col else None
    print("Rows:", len(df))
    print("Unique commits:", total_commits)
    print("Avg files per commit:", avg_files_per_commit)
    # fix type distribution if any
    for c in df.columns:
        if "fix" in c.lower() and "type" in c.lower():
            print("Fix type distribution:")
            print(df[c].value_counts())


def main(argv=None):
    p = argparse.ArgumentParser(description="Lab3 metrics (radon MI for Python, lizard CC/LOC for multi-lang, CodeBERT & BLEU similarities)")
    p.add_argument("--input", "-i", default="/Users/tanishqchaudhari/Desktop/STT/CODE/lab2_output/diff_analysis.csv")
    p.add_argument("--output", "-o", default=None)
    p.add_argument("--model-name", default="microsoft/codebert-base", help="CodeBERT model name")
    p.add_argument("--no-semantic", action="store_true", help="Skip semantic similarity (CodeBERT)")
    p.add_argument("--semantic-threshold", type=float, default=0.80)
    p.add_argument("--token-threshold", type=float, default=0.75)
    p.add_argument("--max-tokens", type=int, default=512, help="max tokens for CodeBERT tokenizer")
    args = p.parse_args(argv)

    input_path = args.input
    if not os.path.exists(input_path):
        print("Input CSV not found:", input_path, file=sys.stderr)
        sys.exit(2)
    output_path = args.output or os.path.splitext(input_path)[0] + "_lab3_metrics.csv"

    df = pd.read_csv(input_path, dtype=str)
    src_before_col, src_after_col, src_before_path_col, src_after_path_col = detect_source_columns(df)

    if src_before_col:
        print("Using embedded source columns:", src_before_col, src_after_col)
    elif src_before_path_col:
        print("Using source paths columns:", src_before_path_col, src_after_path_col)
    else:
        print("No source columns found in CSV. Need 'source_before'/'source_after' or 'source_before_path'/'source_after_path'.", file=sys.stderr)
        sys.exit(2)

    # prepare embedder if requested
    embedder = None
    if not args.no_semantic:
        if AutoTokenizer is None or AutoModel is None or torch is None:
            print("transformers/torch not available; run with --no-semantic or install packages.", file=sys.stderr)
            sys.exit(2)
        print("Loading semantic embedder (this may take a while)...")
        embedder = CodeBERTEmbedder(model_name=args.model_name)

    # Add target columns
    for col in [
        "MI_Before", "MI_After", "CC_Before", "CC_After", "LOC_Before", "LOC_After",
        "MI_Change", "CC_Change", "LOC_Change",
        "Semantic_Similarity", "Token_Similarity",
        "Semantic_Class", "Token_Class", "Classes_Agree"
    ]:
        df[col] = pd.NA

    compute_baseline_stats(df)

    # iterate
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing rows"):
        filename = row.get("filename") or ""
        # get code strings either from embedded columns or by reading paths
        if src_before_col:
            code_before = row.get(src_before_col) or ""
        else:
            path_before = row.get(src_before_path_col) or ""
            code_before = read_source_from_path(path_before)
        if src_after_col:
            code_after = row.get(src_after_col) or ""
        else:
            path_after = row.get(src_after_path_col) or ""
            code_after = read_source_from_path(path_after)

        # Structural metrics
        # MI for Python only (radon)
        mi_b = compute_mi_radon(code_before) if is_python_filename(filename) else math.nan
        mi_a = compute_mi_radon(code_after) if is_python_filename(filename) else math.nan

        # CC and LOC via lizard for multi-language
        cc_b, loc_b = compute_cc_loc_lizard(code_before, filename)
        cc_a, loc_a = compute_cc_loc_lizard(code_after, filename)

        # write structural columns
        df.at[idx, "MI_Before"] = mi_b if not math.isnan(mi_b) else pd.NA
        df.at[idx, "MI_After"] = mi_a if not math.isnan(mi_a) else pd.NA
        df.at[idx, "CC_Before"] = cc_b if not math.isnan(cc_b) else pd.NA
        df.at[idx, "CC_After"] = cc_a if not math.isnan(cc_a) else pd.NA
        df.at[idx, "LOC_Before"] = loc_b if not (loc_b is None or (isinstance(loc_b, float) and math.isnan(loc_b))) else pd.NA
        df.at[idx, "LOC_After"] = loc_a if not (loc_a is None or (isinstance(loc_a, float) and math.isnan(loc_a))) else pd.NA

        # Changes
        try:
            df.at[idx, "MI_Change"] = (float(mi_a) - float(mi_b)) if (not math.isnan(mi_a) and not math.isnan(mi_b)) else pd.NA
        except Exception:
            df.at[idx, "MI_Change"] = pd.NA
        try:
            df.at[idx, "CC_Change"] = (float(cc_a) - float(cc_b)) if (not math.isnan(cc_a) and not math.isnan(cc_b)) else pd.NA
        except Exception:
            df.at[idx, "CC_Change"] = pd.NA
        try:
            if not (loc_a is None or loc_b is None) and not (isinstance(loc_a, float) and math.isnan(loc_a)) and not (isinstance(loc_b, float) and math.isnan(loc_b)):
                df.at[idx, "LOC_Change"] = int(loc_a) - int(loc_b)
            else:
                df.at[idx, "LOC_Change"] = pd.NA
        except Exception:
            df.at[idx, "LOC_Change"] = pd.NA

        # Semantic similarity (CodeBERT)
        sem_sim = math.nan
        if embedder:
            try:
                emb_b = embedder.embed(code_before, max_length=args.max_tokens)
                emb_a = embedder.embed(code_after, max_length=args.max_tokens)
                if emb_b is not None and emb_a is not None:
                    sem_sim = float(cosine_sim(np.asarray(emb_b), np.asarray(emb_a)))
            except Exception:
                sem_sim = math.nan
        df.at[idx, "Semantic_Similarity"] = sem_sim if not (isinstance(sem_sim, float) and math.isnan(sem_sim)) else pd.NA

        # Token similarity BLEU
        token_sim = math.nan
        if sacrebleu is not None:
            try:
                token_sim = token_similarity_bleu(code_before or "", code_after or "")
            except Exception:
                token_sim = math.nan
        df.at[idx, "Token_Similarity"] = token_sim if not (isinstance(token_sim, float) and math.isnan(token_sim)) else pd.NA

        # Classifications
        sem_class = classify_by_threshold(sem_sim, args.semantic_threshold, greater_equal_is_minor=True) if not args.no_semantic else "UNKNOWN"
        token_class = classify_by_threshold(token_sim, args.token_threshold, greater_equal_is_minor=True) if sacrebleu is not None else "UNKNOWN"
        df.at[idx, "Semantic_Class"] = sem_class
        df.at[idx, "Token_Class"] = token_class
        df.at[idx, "Classes_Agree"] = "YES" if (sem_class == token_class and sem_class != "UNKNOWN") else "NO"

    # Save CSV
    df.to_csv(output_path, index=False)
    print("Saved annotated CSV to:", output_path)
    # Basic summaries
    if "Semantic_Class" in df.columns:
        print("Semantic class counts:")
        print(df["Semantic_Class"].value_counts(dropna=False))
    if "Token_Class" in df.columns:
        print("Token class counts:")
        print(df["Token_Class"].value_counts(dropna=False))
    if "Classes_Agree" in df.columns:
        agree_rate = (df["Classes_Agree"] == "YES").mean() if len(df) > 0 else 0.0
        print(f"Agreement rate: {agree_rate:.3f}")


if __name__ == "__main__":
    main()

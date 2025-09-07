#!/usr/bin/env python3
"""
pydriller_diff_analysis.py

Usage:
    # Install dependencies first:
    # pip install pydriller pandas matplotlib tqdm

    # Basic run (assumes repos already cloned into ./butterknife, ./okhttp, ./dagger)
    python3 pydriller_diff_analysis.py

    # Auto-clone missing repos (requires git available)
    python3 pydriller_diff_analysis.py --clone

    # Limit commits per repo (for quick testing)
    python3 pydriller_diff_analysis.py --limit 200
"""

import os
import subprocess
import argparse
import re
import csv
from pydriller import Repository
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

# ----- Configuration: default repos and clone URLs -----
DEFAULT_REPOS = {
    'butterknife': {
        'path': './butterknife',
        'url': 'https://github.com/JakeWharton/butterknife.git'
    }
}

# ----- Helper functions -----
def run_cmd(cmd, cwd=None, check=False):
    """Run a shell command return CompletedProcess"""
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=check)

def clone_repos(repos):
    for name, info in repos.items():
        path = info['path']
        url = info.get('url')
        if os.path.isdir(path):
            print(f"[clone] {name} already present at {path}")
            continue
        if not url:
            print(f"[clone] No URL provided for {name}, skipping clone.")
            continue
        print(f"[clone] Cloning {name} from {url} -> {path}")
        res = run_cmd(['git', 'clone', url, path])
        if res.returncode != 0:
            print(f"  clone failed for {name}: {res.stderr.strip()}")
        else:
            print(f"  cloned {name} successfully")

def git_diff(repo_path, parent_sha, commit_sha, file_path, algorithm):
    """
    Run git diff between parent_sha and commit_sha for file_path using the given algorithm.
    Uses -w and --ignore-blank-lines to ignore whitespace and blank line diffs.
    Returns raw diff text (string). If diff fails, returns an empty string.
    """
    cmd = [
        'git', '-C', repo_path, 'diff',
        f'--diff-algorithm={algorithm}',
        '-w',
        '--ignore-blank-lines',
        parent_sha, commit_sha, '--', file_path
    ]
    try:
        res = run_cmd(cmd)
        return res.stdout or ''
    except Exception as e:
        return f'__GIT_DIFF_ERROR__:{str(e)}'

def normalize_diff_text(diff_text):
    """Normalize diff text: strip each line, remove blank lines, collapse whitespace runs."""
    if not isinstance(diff_text, str) or diff_text == '':
        return ''
    lines = diff_text.splitlines()
    normalized = []
    for ln in lines:
        s = ln.strip()
        if s == '':
            continue
        # collapse any internal whitespace to a single space
        s = re.sub(r'\s+', ' ', s)
        normalized.append(s)
    return '\n'.join(normalized)

def classify_file_type(path):
    """Heuristic classification of file types for plotting/stats."""
    if not isinstance(path, str) or path == '' or path.lower() == 'none':
        return 'Other'
    lower = path.lower()
    basename = os.path.basename(lower)
    if 'readme' in basename:
        return 'README'
    if basename.startswith('license'):
        return 'LICENSE'
    # test heuristics: path contains test or tests or file name starts with test_
    if '/test/' in lower or '/tests/' in lower or lower.startswith('test_') or '/test_' in lower or basename.startswith('test_'):
        return 'TEST'
    src_exts = ['.java', '.kt', '.kotlin', '.py', '.c', '.cpp', '.cc', '.js', '.ts', '.go', '.rs', '.swift', '.scala']
    _, ext = os.path.splitext(lower)
    if ext in src_exts:
        return 'SOURCE'
    return 'Other'

# ----- Main processing -----
def process_repos(repos, limit_commits=None):
    rows = []
    for name, info in repos.items():
        repo_path = info['path']
        if not os.path.isdir(repo_path):
            print(f"[warn] repo path {repo_path} for {name} does not exist, skipping.")
            continue
        print(f"[info] Processing repository '{name}' at {repo_path}")
        commit_count = 0
        # RepositoryMining returns Commit objects
        for commit in Repository(repo_path).traverse_commits():
            # Skip merge commits (multiple parents)
            if len(commit.parents) != 1:
                continue
            parent_sha = commit.parents[0]
            commit_sha = commit.hash
            commit_msg = (commit.msg or '').replace('\n', ' ').strip()
            # iterate modified files in the commit
            for mf in commit.modified_files:
                # pick a path to request diff for -- prefer new_path then old_path
                file_path = mf.new_path if mf.new_path else mf.old_path
                if not file_path:
                    continue
                old_path = mf.old_path
                new_path = mf.new_path
                # run both diffs
                diff_myers_raw = git_diff(repo_path, parent_sha, commit_sha, file_path, 'myers')
                diff_hist_raw = git_diff(repo_path, parent_sha, commit_sha, file_path, 'histogram')
                # normalize
                n_myers = normalize_diff_text(diff_myers_raw)
                n_hist = normalize_diff_text(diff_hist_raw)
                discrepancy = 'No' if n_myers == n_hist else 'Yes'
                rows.append({
                    'repo': name,
                    'old_file_path': old_path,
                    'new_file_path': new_path,
                    'commit_sha': commit_sha,
                    'parent_commit_sha': parent_sha,
                    'commit_message': commit_msg,
                    'diff_myers': diff_myers_raw,
                    'diff_hist': diff_hist_raw,
                    'discrepancy': discrepancy
                })
            commit_count += 1
            if limit_commits and commit_count >= limit_commits:
                print(f"[info] Reached commit limit ({limit_commits}) for {name}")
                break
        print(f"[info] Finished {name}: processed ~{commit_count} commits (modified-file records so far: {len(rows)})")
    df = pd.DataFrame(rows)
    return df

def postprocess_and_plot(df, consolidated_csv='pydriller_diff_consolidated.csv', final_csv='pydriller_diff_final_dataset.csv'):
    # Save consolidated CSV
    df.to_csv(consolidated_csv, index=False)
    print(f"[save] Consolidated CSV -> {consolidated_csv} (rows: {len(df)})")

    # prepare file_type
    def choose_path(row):
        if isinstance(row['new_file_path'], str) and row['new_file_path'].lower() != 'none':
            return row['new_file_path']
        return row['old_file_path']
    df['chosen_path'] = df.apply(choose_path, axis=1)
    df['file_type'] = df['chosen_path'].apply(classify_file_type)

    # compute mismatches
    mismatches = df[df['discrepancy'] == 'Yes']
    counts = mismatches['file_type'].value_counts().to_dict()
    print("[stats] Mismatch counts by file type (top):")
    for k, v in counts.items():
        print(f"  {k}: {v}")

    # Plot requested categories
    categories = ['SOURCE', 'TEST', 'README', 'LICENSE']
    values = [counts.get(cat, 0) for cat in categories]

    plt.figure(figsize=(8,5))
    plt.bar(categories, values)
    plt.title('Number of mismatches by file category')
    plt.xlabel('File category')
    plt.ylabel('# Mismatches')
    plt.tight_layout()
    plot_file = 'mismatches_by_category.png'
    plt.savefig(plot_file)
    print(f"[save] Plot -> {plot_file}")
    plt.close()

    # Save final CSV with essential columns
    cols = ['repo','old_file_path','new_file_path','commit_sha','parent_commit_sha','commit_message','diff_myers','diff_hist','discrepancy','file_type']
    df[cols].to_csv(final_csv, index=False)
    print(f"[save] Final dataset -> {final_csv}")

# ----- CLI -----
def main():
    parser = argparse.ArgumentParser(description='PyDriller diff comparison (myers vs histogram)')
    parser.add_argument('--clone', action='store_true', help='Auto-clone missing default repos')
    parser.add_argument('--limit', type=int, default=None, help='Limit commits per repo (for testing)')
    parser.add_argument('--out-prefix', type=str, default='', help='Prefix for output filenames')
    args = parser.parse_args()

    repos = DEFAULT_REPOS.copy()

    if args.clone:
        clone_repos(repos)

    # sanity check existence
    for name, info in repos.items():
        p = info['path']
        if not os.path.isdir(p):
            print(f"[warn] repo {name} missing at {p} (use --clone or clone manually)")
    # process
    df = process_repos(repos, limit_commits=args.limit)

    # add prefix if provided
    consolidated_csv = f"{args.out_prefix}pydriller_diff_consolidated.csv" if args.out_prefix else 'pydriller_diff_consolidated.csv'
    final_csv = f"{args.out_prefix}pydriller_diff_final_dataset.csv" if args.out_prefix else 'pydriller_diff_final_dataset.csv'

    postprocess_and_plot(df, consolidated_csv=consolidated_csv, final_csv=final_csv)
    print("[done] All finished.")

if __name__ == '__main__':
    main()

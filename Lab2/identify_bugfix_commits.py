#!/usr/bin/env python3
"""
identify_bugfix_commits.py

Scans a local (or remote) git repository and writes a CSV of commits
whose commit message matches a "bug-fix" heuristic.

Usage:
    python identify_bugfix_commits.py --repo-url https://github.com/openebs/openebs.git --repo-dir ./openebs --out-dir ./lab2_output --limit 200
"""

import argparse
import csv
import os
import re
import subprocess
import sys
from pydriller import Repository

BUG_PATTERN = re.compile(
    r"\b("
    r"fix(e[sd]?|ing)?|"
    r"bug(s)?|typo(s)?|"
    r"error(s)?|erroneous|"
    r"issue(s)?|ticket(s)?|"
    r"patch(ed|es|ing)?|"
    r"hotfix|"
    r"correct(ed|ion)?|"
    r"resolv(e[sd]?|ing)?|"
    r"repair(ed|s|ing)?|"
    r"workaround|"
    r"handle(d|s|ing)?|"
    r"prevent(ed|s|ing)?|"
    r"crash(es|ed|ing)?|"
    r"fail(ed|ure|s)?|"
    r"exception(s)?|"
    r"conflict(s)?|"
    r"problem(s)?"
    r")\b",
    re.IGNORECASE,
)

CSV_FIELDS = ["hash", "message", "parents", "is_merge", "modified_files"]

def run_cmd(cmd, cwd=None, check=True):
    res = subprocess.run(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}")
    return res

def clone_or_update(repo_url, repo_dir):
    if not os.path.exists(repo_dir):
        print(f"Cloning {repo_url} -> {repo_dir} ...")
        run_cmd(f"git clone {repo_url} {repo_dir}")
    else:
        print(f"Updating existing repo in {repo_dir} (git pull)...")
        run_cmd("git fetch --all --prune", cwd=repo_dir)
        run_cmd("git pull --ff-only", cwd=repo_dir, check=False)

def safe_join_files(files):
    return ";".join(files)

def identify_commits(repo_dir, out_csv, limit=None):
    print(f"Traversing commits in {repo_dir} and writing candidates to {out_csv} ...")
    count = 0
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, quoting=csv.QUOTE_ALL)
        w.writeheader()
        for commit in Repository(repo_dir).traverse_commits():
            try:
                msg = commit.msg or ""
                if BUG_PATTERN.search(msg):
                    parents = commit.parents or []
                    filenames = []
                    for mf in getattr(commit, "modified_files", []):
                        name = getattr(mf, "new_path", None) or getattr(mf, "old_path", None) or ""
                        if name:
                            filenames.append(name)
                    w.writerow({
                        "hash": commit.hash,
                        "message": msg,
                        "parents": ";".join(parents),
                        "is_merge": "1" if getattr(commit, "merge", False) else "0",
                        "modified_files": safe_join_files(filenames),
                    })
                    count += 1
                    if limit and count >= limit:
                        break
            except Exception as e:
                print(f"[warn] skipping commit {getattr(commit,'hash', '<unknown>')} due to error: {e}", file=sys.stderr)
    print("Done. Collected:", count)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-url", required=True, help="URL of the git repo to clone/fetch")
    p.add_argument("--repo-dir", required=True, help="local path for the git repo")
    p.add_argument("--out-dir", required=True, help="output directory")
    p.add_argument("--limit", type=int, default=200, help="max number of bug-fix commits to collect")
    return p.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    repo_dir = os.path.abspath(args.repo_dir)
    out_csv = os.path.join(os.path.abspath(args.out_dir), "bug_fix_commits.csv")

    clone_or_update(args.repo_url, repo_dir)
    identify_commits(repo_dir, out_csv, limit=args.limit)
    print("Wrote commit CSV:", out_csv)

if __name__ == "__main__":
    main()

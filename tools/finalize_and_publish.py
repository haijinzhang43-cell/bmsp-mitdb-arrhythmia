#!/usr/bin/env python3
"""Fill cover metadata, rebuild submission PDFs, commit, and optionally publish to GitHub.

Usage:
  python tools/finalize_and_publish.py --name "ZHANG San" --student-id 2023111234
  python tools/finalize_and_publish.py --name "ZHANG San" --student-id 2023111234 \
      --token ghp_xxx --repo bmsp-mitdb-arrhythmia --date "January 5, 2027"
"""
import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path("D:/workout/2026-12-29-11-07-46")
REPORT_MD = ROOT / "docs" / "report.md"


def run(cmd, *, cwd=ROOT, check=True, capture=False):
    return subprocess.run(cmd, cwd=cwd, check=check, text=True, capture_output=capture)


def github_api(method, path, token, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"https://api.github.com{path}",
        data=data,
        method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "BMSP-Project-Publisher",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"GitHub API {method} {path} failed: {exc.code} {exc.reason}") from exc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="Full name as on the cover page")
    p.add_argument("--student-id", required=True, help="Student ID")
    p.add_argument("--date", default=date.today().strftime("%B %d, %Y"), help="Submission date")
    p.add_argument("--token", default=os.environ.get("GITHUB_TOKEN", ""), help="GitHub PAT (or GITHUB_TOKEN env)")
    p.add_argument("--repo", default="bmsp-mitdb-arrhythmia", help="Public repository name")
    args = p.parse_args()

    token = args.token.strip()
    repo_url = ""
    username = ""
    if token:
        user = github_api("GET", "/user", token)
        username = user["login"]
        repo_url = f"https://github.com/{username}/{args.repo}"
        try:
            github_api("GET", f"/repos/{username}/{args.repo}", token)
            print(f"Repository exists: {repo_url}")
        except RuntimeError as exc:
            if "404" in str(exc):
                github_api("POST", "/user/repos", token, {
                    "name": args.repo,
                    "public": True,
                    "description": "MIT-BIH ECG arrhythmia beat classification — BMSP course project",
                    "auto_init": False,
                })
                print(f"Created public repository: {repo_url}")
            else:
                raise

    text = REPORT_MD.read_text(encoding="utf-8")
    replacements = {
        "[YOUR NAME]": args.name,
        "[YOUR STUDENT ID]": args.student_id,
        "[SUBMISSION DATE]": args.date,
        "[GITHUB REPOSITORY URL]": repo_url or "[GITHUB REPOSITORY URL]",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    REPORT_MD.write_text(text, encoding="utf-8")

    run([sys.executable, str(ROOT / "tools" / "build_pdfs.py")])
    run([sys.executable, str(ROOT / "tools" / "verify_pdfs.py")])
    run(["git", "add", "-A"])
    commit = run(["git", "commit", "-m", "finalize: fill cover metadata and rebuild submission PDFs"],
                 capture=True)
    print(commit.stdout.strip())

    if token:
        auth_remote = f"https://{username}:{token}@github.com/{username}/{args.repo}.git"
        res = run(["git", "remote", "get-url", "origin"], check=False, capture=True)
        if res.returncode == 0:
            run(["git", "remote", "set-url", "origin", auth_remote])
        else:
            run(["git", "remote", "add", "origin", auth_remote])
        run(["git", "push", "-u", "origin", "main"])
        # Strip credentials from .git/config immediately after push
        run(["git", "remote", "set-url", "origin", f"https://github.com/{username}/{args.repo}.git"])
        print(f"Pushed to {repo_url}")
        print("Submission email subject: BMSP_Project_" + args.student_id + "_" + args.name.replace(" ", ""))
        print("Submission email: 104095153@qq.com (attach both PDFs, tick read receipt)")
    else:
        print("No GitHub token provided. Repository URL placeholder remains in the cover.")
        print("After pushing manually, replace [GITHUB REPOSITORY URL] in docs/report.md and rebuild PDFs.")


if __name__ == "__main__":
    main()

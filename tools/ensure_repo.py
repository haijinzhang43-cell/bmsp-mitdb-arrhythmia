#!/usr/bin/env python3
"""Create public GitHub repo (if needed) and push current main, stripping token afterwards."""
import argparse
import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path("D:/workout/2026-12-29-11-07-46")


def api(method, path, token, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        f"https://api.github.com{path}", data=data, method=method,
        headers={"Accept": "application/vnd.github+json",
                 "Authorization": f"Bearer {token}",
                 "User-Agent": "BMSP-Project-Publisher"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"GitHub API {method} {path}: {e.code} {e.reason}") from e


def git(*args, check=True):
    return subprocess.run(["git", *args], cwd=ROOT, check=check, text=True, capture_output=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="bmsp-mitdb-arrhythmia")
    args = p.parse_args()
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        raise SystemExit("Set GITHUB_TOKEN env var")

    user = api("GET", "/user", token)["login"]
    repo = args.repo
    url = f"https://github.com/{user}/{repo}"
    try:
        api("GET", f"/repos/{user}/{repo}", token)
        print("Repo exists:", url)
    except RuntimeError as e:
        if "404" not in str(e):
            raise
        api("POST", "/user/repos", token, {
            "name": repo,
            "public": True,
            "description": "MIT-BIH ECG arrhythmia beat classification — BMSP course project",
            "auto_init": False,
        })
        print("Created public repo:", url)

    auth = f"https://{user}:{token}@github.com/{user}/{repo}.git"
    if git("remote", "get-url", "origin", check=False).returncode == 0:
        git("remote", "set-url", "origin", auth)
    else:
        git("remote", "add", "origin", auth)
    res = git("push", "-u", "origin", "main")
    print(res.stderr.strip())
    git("remote", "set-url", "origin", url)
    print("Origin cleaned:", git("remote", "get-url", "origin").stdout.strip())
    print("REPO_URL=" + url)


if __name__ == "__main__":
    main()

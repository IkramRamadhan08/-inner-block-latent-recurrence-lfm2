#!/usr/bin/env python3
"""Create a Zenodo *draft* deposit for the v5b2 report (never auto-publishes).

Reads submission/.env (local, gitignored). No token -> dry-run only.

Usage:
    python submission/zenodo_deposit.py --dry-run
    python submission/zenodo_deposit.py --sandbox     # test deposit on sandbox.zenodo.org
    python submission/zenodo_deposit.py --live        # real deposit on zenodo.org
Then open the printed URL, review files/metadata, and click Publish yourself.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUB = ROOT / "submission"
OUT = SUB / "out"
ENV_PATH = SUB / ".env"
META_PATH = OUT / "zenodo_metadata.json"

API = {
    "sandbox": "https://sandbox.zenodo.org/api/deposit/depositions",
    "live": "https://zenodo.org/api/deposit/depositions",
}
WEB = {
    "sandbox": "https://sandbox.zenodo.org/deposit/{id}",
    "live": "https://zenodo.org/deposit/{id}",
}


def load_env() -> dict[str, str]:
    data: dict[str, str] = {}
    if ENV_PATH.exists():
        for raw in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                data[k.strip()] = v.strip().strip('"').strip("'")
    return data


def repo_zip(rebuild: bool = False) -> Path:
    target = OUT / "v5b2-repo-snapshot.zip"
    # The canonical zip is frozen and published in Zenodo v3; never overwrite it
    # implicitly (even on --dry-run), so its MD5 stays equal to the public record.
    if target.exists() and not rebuild:
        return target
    skip_dirs = {".git", "out", "__pycache__"}
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ROOT.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT)
            if any(part in skip_dirs for part in rel.parts):
                continue
            if rel.name == ".env":
                continue
            z.write(p, arcname=str(Path("v5b2-repo") / rel))
    return target


def payload_files(rebuild_zip: bool = False) -> list[Path]:
    files = [
        ROOT / "paper" / "lfm2_looped_latent_hard10_v5b2.pdf",
        ROOT / "paper" / "lfm2_looped_latent_hard10_v5b2.tex",
        ROOT / "paper" / "figures" / "fig1_nll_vs_k.png",
        ROOT / "paper" / "figures" / "fig2_acc_vs_k.png",
        ROOT / "paper" / "figures" / "fig3_multiseed_n500.png",
        ROOT / "paper" / "figures" / "fig4_gap_summary.png",
        ROOT / "paper" / "figures" / "fig5_controls_n500_corrected.png",
        ROOT / "paper" / "figures" / "fig6_architecture.png",
        ROOT / "paper" / "figures" / "visual_abstract.png",
    ]
    missing = [p for p in files if not p.exists()]
    if missing:
        raise SystemExit("Missing artifacts: " + ", ".join(str(p) for p in missing))
    files.append(repo_zip(rebuild=rebuild_zip))
    return files


def request(method: str, url: str, token: str, body: bytes | None = None,
            content_type: str | None = None) -> dict:
    headers = {"Authorization": f"Bearer {token}"}
    if content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:600]
        raise SystemExit(f"Zenodo HTTP {e.code} on {method} {url}:\n{detail}")


def multipart_upload(url: str, token: str, path: Path) -> dict:
    boundary = "----zenodo" + uuid.uuid4().hex
    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    parts = []
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"name\"\r\n\r\n{path.name}\r\n".encode()
    )
    parts.append(
        (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
         f"filename=\"{path.name}\"\r\nContent-Type: {ctype}\r\n\r\n").encode()
    )
    parts.append(path.read_bytes())
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    return request("POST", url, token, b"".join(parts),
                   f"multipart/form-data; boundary={boundary}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="only show what would be uploaded")
    ap.add_argument("--sandbox", action="store_true", help="create draft on sandbox.zenodo.org")
    ap.add_argument("--live", action="store_true", help="create draft on zenodo.org")
    ap.add_argument("--rebuild-zip", action="store_true",
                    help="regenerate v5b2-repo-snapshot.zip (default: reuse frozen canonical zip)")
    args = ap.parse_args()

    env = load_env()
    files = payload_files(rebuild_zip=args.rebuild_zip)
    meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}

    print(f"Title : {meta.get('metadata', {}).get('title')}")
    print(f"Files : {len(files)}")
    for p in files:
        print(f"  - {p.name} ({p.stat().st_size} bytes)")

    if args.dry_run or not (args.sandbox or args.live):
        print("\nDRY RUN only. Nothing uploaded. Run with --sandbox or --live to create a draft.")
        return

    token = env.get("ZENODO_TOKEN", "").strip()
    if not token:
        raise SystemExit("ZENODO_TOKEN is empty in submission/.env")

    target = "live" if args.live else "sandbox"
    base = API[target]
    print(f"\nCreating draft on Zenodo [{target}] ...")
    dep = request("POST", base, token, b"{}", "application/json")
    dep_id = dep["id"]
    links = dep["links"]
    request("PUT", links["self"], token,
            json.dumps(meta).encode("utf-8"), "application/json")
    for p in files:
        print("  uploading", p.name, flush=True)
        multipart_upload(links["files"], token, p)

    print("\nDRAFT READY (not published):")
    print("  DOI  :", dep.get("doi", "(assigned on publish)"))
    print("  URL  :", WEB[target].format(id=dep_id))
    print("Review metadata/files in browser and click Publish when ready.")


if __name__ == "__main__":
    main()

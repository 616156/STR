"""Download pinned Qwen3-14B and one published TC layer; never use a GPU."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "experiment/outputs/reviewer2_qwen_20261110/qwen3_14b"
ASSETS = OUT / "assets"
REPOS = [
    ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18", "model"),
    ("mwhanna/qwen3-14b-transcoders-lowl0", "2ec4125bda5cba0542c278874c868a9bd5e57eb7", "tc"),
]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def get(url, **kwargs):
    last = None
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=60, **kwargs)
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            last = type(error).__name__
            print(json.dumps({"event": "metadata_retry", "attempt": attempt + 1, "error_type": last}), flush=True)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("Public asset metadata request failed: " + str(last))


def download_file(repo, revision, file_info, destination):
    name = file_info["path"]
    total = file_info["size"]
    expected = file_info.get("lfs", {}).get("oid")
    target = destination / name
    if target.exists() and target.stat().st_size == total:
        actual = digest(target)
        if not expected or actual == expected:
            return {"path": str(target), "bytes": total, "sha256": actual, "lfs_sha256": expected}
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    target.parent.mkdir(parents=True, exist_ok=True)
    if total < 32 << 20:
        response = get(url)
        target.with_suffix(target.suffix + ".part").write_bytes(response.content)
        target.with_suffix(target.suffix + ".part").replace(target)
    else:
        response = get(url, allow_redirects=False)
        signed_url = response.headers.get("Location", url)
        parts = destination / ".ranges" / name
        parts.mkdir(parents=True, exist_ok=True)
        size = 16 << 20

        def fetch(start):
            end = min(total, start + size) - 1
            part = parts / str(start)
            if part.exists() and part.stat().st_size == end - start + 1:
                return
            for attempt in range(5):
                try:
                    session = requests.Session()
                    session.trust_env = False
                    with session.get(signed_url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=90) as stream:
                        if stream.status_code != 206 or stream.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
                            raise RuntimeError("Unexpected range response")
                        with part.with_suffix(".tmp").open("wb") as handle:
                            for block in stream.iter_content(1 << 20):
                                handle.write(block)
                    assert part.with_suffix(".tmp").stat().st_size == end - start + 1
                    part.with_suffix(".tmp").replace(part)
                    return
                except Exception as error:
                    print(json.dumps({"event": "range_retry", "file": name, "start": start, "attempt": attempt + 1, "error_type": type(error).__name__}), flush=True)
                    time.sleep(2)
            raise RuntimeError("Range download failed; signed URL intentionally omitted") from None

        starts = list(range(0, total, size))
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            for count, _ in enumerate(pool.map(fetch, starts), 1):
                if count % 16 == 0 or count == len(starts):
                    print(json.dumps({"event": "download_progress", "file": name, "parts_done": count, "parts_total": len(starts)}), flush=True)
        temporary = target.with_suffix(target.suffix + ".part")
        with temporary.open("wb") as handle:
            for start in starts:
                with (parts / str(start)).open("rb") as part_stream:
                    for block in iter(lambda: part_stream.read(8 << 20), b""):
                        handle.write(block)
        temporary.replace(target)
    assert target.stat().st_size == total
    actual = digest(target)
    assert not expected or actual == expected, "Downloaded file hash mismatch"
    result = {"path": str(target), "bytes": total, "sha256": actual, "lfs_sha256": expected}
    print(json.dumps({"event": "asset_verified", **result}), flush=True)
    return result


def main():
    started = time.time()
    ASSETS.mkdir(parents=True, exist_ok=True)
    dump(ASSETS / "download_started.json", {"pid": os.getpid(), "started_unix": started, "repos": REPOS, "tc_layer": 19, "gpu_used": False})
    outputs = []
    for repo, revision, folder in REPOS:
        destination = ASSETS / folder
        listing = get(f"https://huggingface.co/api/models/{repo}/tree/{revision}", params={"expand": "true"}).json()
        selected = [f for f in listing if f.get("type") == "file" and (
            (folder == "model" and f["path"] != ".gitattributes") or
            (folder == "tc" and f["path"] in {"layer_19.safetensors", "config.yaml", "wandb-config.yaml", "README.md"})
        )]
        dump(destination / "source_manifest.json", {"repo": repo, "revision": revision, "files": selected})
        outputs.extend(download_file(repo, revision, f, destination) for f in selected)
    dump(ASSETS / "complete.json", {"seconds": time.time() - started, "files": outputs, "repos": REPOS, "tc_layer": 19, "gpu_used": False})


if __name__ == "__main__":
    main()

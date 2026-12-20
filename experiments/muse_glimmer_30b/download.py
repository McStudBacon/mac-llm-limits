"""Download text-only shards (1-4) of meta-models/Muse-Glimmer-1.5-30B-NVFP4.

Skips model-00005-of-00005.safetensors (1.73 GB vision tower), saving disk & RAM.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
ASSISTANT_REPO_ID = "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
ASSISTANT_FILES = [
    "config.json",
    "hf_quant_config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "README.md",
]
REQUIRED_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
    "model-00001-of-00005.safetensors",
    "model-00002-of-00005.safetensors",
    "model-00003-of-00005.safetensors",
    "model-00004-of-00005.safetensors",
]


def download_text_only(repo_id: str = REPO_ID, include_vision: bool = False) -> Path:
    ignore = [] if include_vision else ["model-00005-of-00005.safetensors"]
    print(f"Downloading {repo_id} (ignore_patterns={ignore})...")
    snap = snapshot_download(
        repo_id=repo_id,
        ignore_patterns=ignore,
    )
    snap_path = Path(snap)
    print(f"Snapshot dir: {snap_path}")

    missing = [f for f in REQUIRED_FILES if not (snap_path / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing expected files in {snap_path}: {missing}")

    total_bytes = 0
    for f in REQUIRED_FILES:
        sz = (snap_path / f).stat().st_size
        total_bytes += sz
        if sz > 1e6:
            print(f"  {f:40s} {sz / 1e9:6.2f} GB")
    print(f"Verified text-only files: {total_bytes / 1e9:.2f} GB ({total_bytes / 1024**3:.2f} GiB)")

    usage = shutil.disk_usage("/System/Volumes/Data")
    print(f"Free disk: {usage.free / 1024**3:.1f} GiB")
    return snap_path


def download_assistant(repo_id: str = ASSISTANT_REPO_ID) -> Path:
    print(f"Downloading DFlash-2 assistant {repo_id}...")
    snap = snapshot_download(
        repo_id=repo_id,
        allow_patterns=ASSISTANT_FILES,
    )
    snap_path = Path(snap)
    print(f"Assistant snapshot dir: {snap_path}")
    missing = [f for f in ASSISTANT_FILES if not (snap_path / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing expected assistant files in {snap_path}: {missing}")
    total_bytes = sum((snap_path / f).stat().st_size for f in ASSISTANT_FILES)
    print(f"Verified assistant files: {total_bytes / 1e9:.2f} GB ({total_bytes / 1024**3:.2f} GiB)")
    usage = shutil.disk_usage("/System/Volumes/Data")
    print(f"Free disk: {usage.free / 1024**3:.1f} GiB")
    return snap_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Muse-Glimmer-1.5-30B-NVFP4 text shards")
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--include-vision", action="store_true")
    parser.add_argument("--assistant", action="store_true", help="Download DFlash-2 NVFP4 assistant (1.87 GB)")
    parser.add_argument("--assistant-repo-id", default=ASSISTANT_REPO_ID)
    args = parser.parse_args()
    if args.assistant:
        download_assistant(repo_id=args.assistant_repo_id)
    else:
        download_text_only(repo_id=args.repo_id, include_vision=args.include_vision)


if __name__ == "__main__":
    main()

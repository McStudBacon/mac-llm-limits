"""Download the EAGLE-3 draft checkpoint for Track #2 (`Qwen3-4B-Instruct-2507`).

Saves `Zjcxy-SmartAI/Eagle3-Qwen3-4B-Instruct-2507-zh` (~417 MB, Apache 2.0) into
`models/eagle3_cache/zjcxy/`, where `experiments/eagle3/runner.py` loads and
quantizes it to 4-bit (`group_size=64`) on load.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPO_ID = "Zjcxy-SmartAI/Eagle3-Qwen3-4B-Instruct-2507-zh"
DEFAULT_OUT_DIR = REPO_ROOT / "models" / "eagle3_cache" / "zjcxy"
ALLOW_PATTERNS = ["config.json", "model.safetensors", "README.md"]


def download_eagle3_draft(repo_id: str = DEFAULT_REPO_ID, out_dir: Path = DEFAULT_OUT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo_id} -> {out_dir} ...")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(out_dir),
        allow_patterns=ALLOW_PATTERNS,
    )
    missing = [f for f in ("config.json", "model.safetensors") if not (out_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing expected files in {out_dir}: {missing}")
    sz_mb = sum((out_dir / f).stat().st_size for f in ALLOW_PATTERNS if (out_dir / f).exists()) / 1e6
    print(f"Verified EAGLE-3 draft files in {out_dir} ({sz_mb:.1f} MB)")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Track #2 EAGLE-3 draft head")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    download_eagle3_draft(repo_id=args.repo_id, out_dir=args.out_dir)


if __name__ == "__main__":
    main()

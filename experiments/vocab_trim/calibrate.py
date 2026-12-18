"""Calibrate activation-covariance PCA (H-PCA) and channel RMS (H_rms) for Qwen3 LM head.

Uses STRICTLY DISJOINT calibration data (WikiText-2 *train* split + hardcoded generic
code/math/multilingual prose) — zero overlap with harness/eval_sets/.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import mlx.core as mx
import mlx_lm
import numpy as np

DEFAULT_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
CACHE_DIR = Path(__file__).resolve().parents[2] / "models" / "vocab_trim_cache"
DEFAULT_CAL_PATH = CACHE_DIR / "qwen3_4b_cal.npz"
DS_SERVER = "https://datasets-server.huggingface.co/rows"

GENERIC_PROSE_BLOCKS = [
    """def binary_search(arr, target):
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1

SELECT dept, AVG(salary) AS avg_sal
FROM employees
GROUP BY dept
HAVING COUNT(*) >= 5
ORDER BY avg_sal DESC
LIMIT 3;
""",
    """Consider the integral I = int_0^1 x^2 exp(-x) dx. Integrating by parts twice yields
I = 2 - 5/e. In linear algebra, any symmetric positive semi-definite matrix A admits an
orthogonal eigendecomposition A = Q Lambda Q^T with non-negative eigenvalues lambda_i >= 0.
Probability bounds such as Markov's inequality, Chebyshev's inequality, and Hoeffding's
bound control tail deviations of sums of independent random variables.
""",
    """Modern processors combine superscalar out-of-order execution, speculative branch
prediction, hardware prefetchers, and multi-level caches to hide DRAM latency. On a
unified-memory system, GPU shaders and CPU cores share a coherent physical memory pool,
eliminating PCIe copy overhead at the cost of competing for total memory bandwidth.
""",
    """Le train rapide est arrivé à la gare avant le coucher du soleil. Les chercheurs étudient
la stabilité numérique des algorithmes de décomposition matricielle.
El tren rápido llegó a la estación cinco minutos antes del atardecer. Los sistemas
distribuidos requieren consenso tolerante a fallos.
Der schnelle Zug kam fünf Minuten vor Sonnenuntergang am Bahnhof an. Die Optimierung
von Speicherzugriffen beschleunigt die Inferenz kleiner Sprachmodelle erheblich.
""",
]


def fetch_wikitext2_train(n_rows: int = 100) -> str:
    params = urllib.parse.urlencode(
        {
            "dataset": "Salesforce/wikitext",
            "config": "wikitext-2-raw-v1",
            "split": "train",
            "offset": 0,
            "length": n_rows,
        }
    )
    url = f"{DS_SERVER}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "mac-llm-limits-vocab-trim/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    lines = []
    for item in data.get("rows", []):
        txt = item["row"]["text"].strip()
        if txt:
            lines.append(txt)
    return "\n\n".join(lines)


def run_calibration(
    model_id: str = DEFAULT_MODEL,
    out_path: Path = DEFAULT_CAL_PATH,
    max_tokens: int = 3584,
    chunk_size: int = 512,
    top_rank: int = 512,
) -> Path:
    t0 = time.perf_counter()
    print(f"Fetching disjoint WikiText-2 *train* rows (0..99)...")
    wt2_train = fetch_wikitext2_train(100)
    full_text = wt2_train + "\n\n" + "\n\n".join(GENERIC_PROSE_BLOCKS)

    print(f"Loading model {model_id}...")
    model, tok = mlx_lm.load(model_id)
    ids = tok.encode(full_text, add_special_tokens=False)
    ids = ids[:max_tokens]
    print(f"Calibration token count: {len(ids)} (chunk_size={chunk_size})")
    if len(ids) < 2048:
        raise RuntimeError(f"Expected >= 2048 calibration tokens, got {len(ids)}")

    chunks_h = []
    for s in range(0, len(ids), chunk_size):
        chunk = ids[s : s + chunk_size]
        if len(chunk) < 16:
            continue
        h = model.model(mx.array([chunk], dtype=mx.int32))[0]  # [L, H]
        mx.eval(h)
        chunks_h.append(np.asarray(h.astype(mx.float32), dtype=np.float32))

    H_cal = np.concatenate(chunks_h, axis=0)
    n_cal, hidden = H_cal.shape
    print(f"Collected H_cal: {H_cal.shape}")

    ch_rms = np.sqrt(np.mean(H_cal ** 2, axis=0)).astype(np.float32)
    ch_order = np.argsort(ch_rms)[::-1].astype(np.int32)

    # Uncentered second moment H^T H / N (exact for linear logits W @ h)
    cov = (H_cal.T @ H_cal) / float(n_cal)
    eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    tot = float(np.sum(eigvals))
    print("H-PCA cumulative energy:")
    for r in (64, 128, 256, 384, 512):
        print(f"  rank {r:3d}: {100.0 * float(np.sum(eigvals[:r])) / tot:.3f}%")
    print(
        f"H_rms stats: min={ch_rms.min():.4f}, median={np.median(ch_rms):.4f}, "
        f"p90={np.percentile(ch_rms, 90):.4f}, max={ch_rms.max():.4f}"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        ch_rms=ch_rms,
        ch_order=ch_order,
        pca_Q=eigvecs[:, :top_rank].astype(np.float32),
        pca_eigvals=eigvals[:top_rank].astype(np.float32),
        total_eigval_sum=np.array(tot, dtype=np.float64),
        n_cal=np.array(n_cal, dtype=np.int32),
        hidden_size=np.array(hidden, dtype=np.int32),
    )
    print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {time.perf_counter() - t0:.1f}s")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Qwen3 LM-head stats on disjoint data")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default=str(DEFAULT_CAL_PATH))
    parser.add_argument("--max-tokens", type=int, default=3584)
    parser.add_argument("--chunk-size", type=int, default=512)
    args = parser.parse_args()
    run_calibration(
        model_id=args.model,
        out_path=Path(args.out),
        max_tokens=args.max_tokens,
        chunk_size=args.chunk_size,
    )


if __name__ == "__main__":
    main()

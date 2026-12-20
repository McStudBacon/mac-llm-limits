"""Zero-dependency local UI harness for mac-llm-limits.

Launch:
  ./harness/run.sh ui/server.py --host 127.0.0.1 --port 8765

Enforces:
- Rule 1: Read-only against locked harness/ and results/.
- Rule 6: Global GPU lock so at most one GPU job (benchmark subprocess OR playground
  generation) executes at a time.
"""

from __future__ import annotations

import argparse
import collections
import csv
import gc
import json
import mimetypes
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_DIR = REPO_ROOT / "harness"
RESULTS_DIR = REPO_ROOT / "results"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
UI_DIR = Path(__file__).resolve().parent
RUN_SH = HARNESS_DIR / "run.sh"
DEFAULT_QWEN_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
MUSE_REPO_ID = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
HARNESS_LOCK_COMMIT = "517ed26"

if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))


def _git_cmd(args: List[str]) -> str:
    try:
        out = subprocess.check_output(
            ["git"] + args,
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def _check_muse_available() -> Tuple[bool, Optional[Path]]:
    try:
        from huggingface_hub import snapshot_download

        snap = Path(
            snapshot_download(
                repo_id=MUSE_REPO_ID,
                ignore_patterns=["model-00005-of-00005.safetensors"],
                local_files_only=True,
            )
        )
        needed = [
            "config.json",
            "tokenizer.json",
            "model-00001-of-00005.safetensors",
            "model-00002-of-00005.safetensors",
            "model-00003-of-00005.safetensors",
            "model-00004-of-00005.safetensors",
        ]
        ok = all((snap / f).exists() for f in needed)
        return ok, (snap if ok else None)
    except Exception:
        return False, None


def get_presets() -> List[Dict[str, Any]]:
    eagle_exists = (REPO_ROOT / "models" / "eagle3_cache" / "zjcxy").exists()
    vocab_exists = (EXPERIMENTS_DIR / "vocab_trim" / "runner.py").exists()
    pv_exists = (EXPERIMENTS_DIR / "parallel_voting" / "runner.py").exists()
    muse_ok, _ = _check_muse_available()

    return [
        {
            "id": "baseline",
            "name": "Baseline (Qwen3-4B 4-bit)",
            "track": "baseline",
            "model_id": DEFAULT_QWEN_MODEL,
            "runner": None,
            "runner_args": {},
            "kind": "qwen4b",
            "available": True,
            "description": "Stock mlx_lm BaselineRunner on Qwen3-4B-Instruct-2507-4bit.",
        },
        {
            "id": "vocab_trim",
            "name": "Track #5 · Script Trim (105k)",
            "track": "speed_decode",
            "model_id": DEFAULT_QWEN_MODEL,
            "runner": "experiments/vocab_trim/runner.py:build_runner",
            "runner_args": {"mode": "script_trim"},
            "kind": "qwen4b",
            "available": vocab_exists,
            "description": "In-place row-permuted embed_tokens (105,187/151,936 kept, +1 MB RAM).",
        },
        {
            "id": "parallel_voting",
            "name": "Track #3 · Parallel Voting (B=4)",
            "track": "quality_math",
            "model_id": DEFAULT_QWEN_MODEL,
            "runner": "experiments/parallel_voting/runner.py:build_runner",
            "runner_args": {
                "mode": "adaptive",
                "stage2_batch": 4,
                "temp": 0.80,
                "top_p": 0.95,
                "conf_threshold": -0.15,
                "vote": "deepconf",
                "quorum": 2,
                "use_metal_b4": True,
                "seed": 42,
            },
            "kind": "qwen4b",
            "available": pv_exists,
            "description": "Adaptive B=4 parallel sampling + DeepConf voting + Metal qmv_multi_b4.",
        },
        {
            "id": "eagle3",
            "name": "Track #2 · EAGLE-3 (k=3 Adaptive)",
            "track": "speed_decode",
            "model_id": DEFAULT_QWEN_MODEL,
            "runner": "experiments/eagle3/runner.py:create_runner",
            "runner_args": {},
            "kind": "qwen4b",
            "available": eagle_exists and (EXPERIMENTS_DIR / "eagle3" / "runner.py").exists(),
            "description": "EAGLE-3 4-bit draft + Metal qmv_seq_a2_half + adaptive draft length.",
        },
        {
            "id": "muse_glimmer_30b",
            "name": "Muse-Glimmer-1.5-30B (NVFP4)",
            "track": "experimental",
            "model_id": MUSE_REPO_ID,
            "runner": None,
            "runner_args": {},
            "kind": "muse30b",
            "available": muse_ok,
            "description": (
                "Native MLX NVFP4 text-only 30B (Shards 1-4, 15.67 GB)."
                if muse_ok
                else "Downloading Shards 1-4 in background (not ready yet)."
            ),
        },
    ]


def parse_results_tsv() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    tsv_path = RESULTS_DIR / "results.tsv"
    rows: List[Dict[str, Any]] = []
    if not tsv_path.exists():
        return rows, {}

    with tsv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            val_str = r.get("value", "")
            try:
                val_num: Optional[float] = float(val_str)
            except ValueError:
                val_num = None
            exp = r.get("experiment", "")
            notes = r.get("notes", "")
            is_reverted = "reverted" in exp.lower() or notes.upper().startswith("REVERTED")
            is_baseline = exp == "baseline"
            rows.append(
                {
                    "date": r.get("date", ""),
                    "track": r.get("track", ""),
                    "experiment": exp,
                    "git_commit": r.get("git_commit", ""),
                    "metric": r.get("metric", ""),
                    "value": val_str,
                    "value_num": val_num,
                    "notes": notes,
                    "status": "baseline" if is_baseline else ("reverted" if is_reverted else "kept"),
                }
            )

    higher_is_better = {
        "speed_decode": True,
        "speed_prefill": True,
        "quality_math": True,
        "quality_knowledge": True,
        "memory": False,
        "quality_ppl": False,
    }

    summary: Dict[str, Any] = {}
    for row in rows:
        t = row["track"]
        if row["value_num"] is None:
            continue
        entry = summary.setdefault(
            t,
            {
                "track": t,
                "metric": row["metric"],
                "higher_is_better": higher_is_better.get(t, True),
                "baseline": None,
                "baseline_exp": None,
                "best": None,
                "best_exp": None,
                "delta": None,
                "delta_pct": None,
            },
        )
        if row["status"] == "baseline":
            entry["baseline"] = row["value_num"]
            entry["baseline_exp"] = row["experiment"]
            if entry["best"] is None:
                entry["best"] = row["value_num"]
                entry["best_exp"] = row["experiment"]
        elif row["status"] != "reverted":
            hib = entry["higher_is_better"]
            if entry["best"] is None or (
                (row["value_num"] > entry["best"]) if hib else (row["value_num"] < entry["best"])
            ):
                entry["best"] = row["value_num"]
                entry["best_exp"] = row["experiment"]

    for entry in summary.values():
        b, best = entry["baseline"], entry["best"]
        if b is not None and best is not None:
            entry["delta"] = best - b
            entry["delta_pct"] = ((best - b) / b * 100.0) if b != 0 else 0.0

    return rows, summary


def list_docs() -> List[Dict[str, str]]:
    docs: List[Dict[str, str]] = []
    for p in sorted(RESULTS_DIR.glob("*.md")):
        rel = str(p.relative_to(REPO_ROOT))
        docs.append({"title": p.name, "group": "Results", "path": rel})
    for p in sorted(EXPERIMENTS_DIR.glob("*/NOTES.md")):
        rel = str(p.relative_to(REPO_ROOT))
        docs.append({"title": f"{p.parent.name}/NOTES.md", "group": "Experiments", "path": rel})
    return docs


def _clear_mlx_memory() -> None:
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass


class HarnessState:
    """Thread-safe coordinator enforcing Rule 6 (one GPU job at a time)."""

    def __init__(self) -> None:
        self.gpu_lock = threading.Lock()
        self.meta_lock = threading.Lock()

        # Active job tracking
        self.job_id: Optional[str] = None
        self.job_kind: Optional[str] = None  # "benchmark" | "playground"
        self.job_label: Optional[str] = None
        self.job_cmd: Optional[str] = None
        self.job_started: Optional[float] = None
        self.job_finished: Optional[float] = None
        self.job_rc: Optional[int] = None
        self.job_running: bool = False
        self.job_proc: Optional[subprocess.Popen] = None
        self.job_logs: collections.deque[str] = collections.deque(maxlen=2000)
        self.job_seq: int = 0

        # Cached playground model
        self.pg_preset_id: Optional[str] = None
        self.pg_signature: Optional[str] = None
        self.pg_runner: Any = None
        self.pg_tok: Any = None

    def _append_log(self, line: str) -> None:
        with self.meta_lock:
            self.job_logs.append(line.rstrip("\n"))
            self.job_seq += 1

    def status_dict(self, since: int = 0) -> Dict[str, Any]:
        with self.meta_lock:
            elapsed = None
            if self.job_started is not None:
                end = time.time() if self.job_running else (self.job_finished or time.time())
                elapsed = round(end - self.job_started, 2)
            logs = list(self.job_logs)
            return {
                "state": "running" if self.job_running else "idle",
                "job_id": self.job_id,
                "kind": self.job_kind,
                "label": self.job_label,
                "cmd": self.job_cmd,
                "elapsed_sec": elapsed,
                "returncode": self.job_rc,
                "loaded_model": self.pg_preset_id,
                "seq": self.job_seq,
                "logs": logs[-300:] if since == 0 else logs,
            }

    def unload_playground_unlocked(self) -> None:
        had = self.pg_runner is not None
        self.pg_runner = None
        self.pg_tok = None
        self.pg_preset_id = None
        self.pg_signature = None
        if had:
            _clear_mlx_memory()

    def unload_playground(self) -> bool:
        if not self.gpu_lock.acquire(blocking=False):
            return False
        try:
            self.unload_playground_unlocked()
            return True
        finally:
            self.gpu_lock.release()

    def start_job(self, cmd: List[str], label: str) -> Tuple[bool, Dict[str, Any]]:
        if not self.gpu_lock.acquire(blocking=False):
            return False, {"error": "A GPU job is already running (Rule 6)."}

        self.unload_playground_unlocked()
        jid = uuid.uuid4().hex[:8]
        with self.meta_lock:
            self.job_id = jid
            self.job_kind = "benchmark"
            self.job_label = label
            self.job_cmd = " ".join(cmd)
            self.job_started = time.time()
            self.job_finished = None
            self.job_rc = None
            self.job_running = True
            self.job_logs.clear()
            self.job_seq += 1

        def _worker() -> None:
            rc = -1
            try:
                self._append_log(f"$ {' '.join(cmd)}")
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(REPO_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                with self.meta_lock:
                    self.job_proc = proc
                assert proc.stdout is not None
                for line in proc.stdout:
                    self._append_log(line)
                rc = proc.wait()
                self._append_log(f"[exit code {rc}]")
            except Exception as exc:
                self._append_log(f"[error] {exc}")
            finally:
                with self.meta_lock:
                    self.job_proc = None
                    self.job_rc = rc
                    self.job_finished = time.time()
                    self.job_running = False
                    self.job_seq += 1
                self.gpu_lock.release()

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return True, {"job_id": jid, "label": label, "cmd": " ".join(cmd)}

    def cancel_job(self) -> Dict[str, Any]:
        with self.meta_lock:
            proc = self.job_proc
        if proc is None:
            return {"cancelled": False, "message": "No running subprocess."}
        try:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
            self._append_log("[cancelled by user]")
            return {"cancelled": True}
        except Exception as exc:
            return {"cancelled": False, "message": str(exc)}

    def _ensure_loaded_unlocked(self, preset: Dict[str, Any], fuse: bool = False, trim_lm_head: bool = False) -> Tuple[Any, Any]:
        sig = json.dumps(
            {
                "id": preset["id"],
                "runner": preset["runner"],
                "runner_args": preset["runner_args"],
                "fuse": fuse,
                "trim_lm_head": trim_lm_head,
            },
            sort_keys=True,
        )
        if self.pg_runner is not None and self.pg_signature == sig:
            return self.pg_runner, self.pg_tok

        self.unload_playground_unlocked()
        if preset["kind"] == "muse30b":
            ok, snap = _check_muse_available()
            if not ok or snap is None:
                raise RuntimeError("Muse-Glimmer-1.5-30B-NVFP4 shards 1-4 are not downloaded yet.")
            mg_dir = str(EXPERIMENTS_DIR / "muse_glimmer_30b")
            if mg_dir not in sys.path:
                sys.path.insert(0, mg_dir)
            import bench as mg_bench  # noqa: E402
            import model as mg_model  # noqa: E402

            tok = mg_bench._load_tokenizer(snap)
            mdl = mg_model.load_muse_glimmer_nvfp4(
                snap,
                tokenizer=tok,
                fuse_projections=fuse,
                trim_lm_head=trim_lm_head,
            )
            self.pg_runner = mdl
            self.pg_tok = tok
        else:
            from runner import load_runner  # noqa: E402

            r = load_runner(
                model_id=preset["model_id"],
                runner_spec=preset["runner"],
                runner_args=preset["runner_args"] or None,
            )
            self.pg_runner = r
            self.pg_tok = r.tokenizer

        self.pg_preset_id = preset["id"]
        self.pg_signature = sig
        return self.pg_runner, self.pg_tok

    def _run_one_preset_unlocked(
        self,
        preset: Dict[str, Any],
        prompt: str,
        max_tokens: int,
        mode: str,
        fuse: bool,
        trim_lm_head: bool,
        reasoning_effort: str,
    ) -> Dict[str, Any]:
        t_load0 = time.perf_counter()
        already_loaded = self.pg_preset_id == preset["id"]
        obj, tok = self._ensure_loaded_unlocked(preset, fuse=fuse, trim_lm_head=trim_lm_head)
        load_sec = 0.0 if already_loaded else (time.perf_counter() - t_load0)

        t0 = time.perf_counter()
        if preset["kind"] == "muse30b":
            import bench as mg_bench  # noqa: E402

            ptoks = mg_bench._format_prompt(tok, prompt, reasoning_effort=reasoning_effort)
            res = mg_bench.generate_greedy(obj, tok, ptoks, max_tokens=max_tokens, stop_on_eos=True)
            return {
                "preset_id": preset["id"],
                "preset_name": preset["name"],
                "text": res["text"],
                "prompt_tokens": res["prompt_tokens"],
                "gen_tokens": res["gen_tokens"],
                "decode_tps": round(res["decode_tps"], 2),
                "prefill_tps": round(res["prefill_tps"], 1),
                "latency_sec": round(time.perf_counter() - t0, 3),
                "load_sec": round(load_sec, 2),
                "peak_memory_gb": round(res["peak_memory_gb"], 3),
                "finish_reason": res["finish_reason"],
            }

        if mode == "answer":
            ans = obj.generate_answer(prompt, max_tokens=max_tokens, category="math")
            tps = (ans.gen_tokens / ans.latency_sec) if ans.latency_sec > 0 else 0.0
            import mlx.core as mx

            return {
                "preset_id": preset["id"],
                "preset_name": preset["name"],
                "text": ans.text,
                "prompt_tokens": len(obj.encode(obj.format_chat(prompt), add_special_tokens=False)),
                "gen_tokens": int(ans.gen_tokens),
                "decode_tps": round(float(tps), 2),
                "prefill_tps": None,
                "latency_sec": round(float(ans.latency_sec), 3),
                "load_sec": round(load_sec, 2),
                "peak_memory_gb": round(float(mx.get_peak_memory() / 1e9), 3),
                "finish_reason": "answer",
            }

        formatted = obj.format_chat(prompt)
        ptoks = obj.encode(formatted, add_special_tokens=False)
        res = obj.generate_timed(ptoks, max_tokens=max_tokens, stop_on_eos=True)
        return {
            "preset_id": preset["id"],
            "preset_name": preset["name"],
            "text": res.text,
            "prompt_tokens": int(res.prompt_tokens),
            "gen_tokens": int(res.gen_tokens),
            "decode_tps": round(float(res.decode_tps), 2),
            "prefill_tps": round(float(res.prefill_tps), 1),
            "latency_sec": round(float(time.perf_counter() - t0), 3),
            "load_sec": round(load_sec, 2),
            "peak_memory_gb": round(float(res.peak_memory_gb), 3),
            "finish_reason": res.finish_reason,
        }

    def run_playground(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        if not self.gpu_lock.acquire(blocking=False):
            return 409, {"error": "A GPU job is already running (Rule 6)."}

        presets_map = {p["id"]: p for p in get_presets()}
        pid_a = payload.get("preset_a", "baseline")
        pid_b = payload.get("preset_b") or None
        prompt = (payload.get("prompt") or "").strip()
        if not prompt:
            self.gpu_lock.release()
            return 400, {"error": "Prompt is required."}
        if pid_a not in presets_map or not presets_map[pid_a]["available"]:
            self.gpu_lock.release()
            return 400, {"error": f"Preset {pid_a!r} is not available."}
        if pid_b and (pid_b not in presets_map or not presets_map[pid_b]["available"]):
            self.gpu_lock.release()
            return 400, {"error": f"Preset {pid_b!r} is not available."}

        max_tokens = max(16, min(1024, int(payload.get("max_tokens", 256))))
        mode = payload.get("mode", "generate")
        fuse = bool(payload.get("fuse", False))
        trim_lm_head = bool(payload.get("trim_lm_head", False))
        reasoning_effort = str(payload.get("reasoning_effort", "low"))

        with self.meta_lock:
            self.job_id = uuid.uuid4().hex[:8]
            self.job_kind = "playground"
            self.job_label = f"Playground: {pid_a}" + (f" vs {pid_b}" if pid_b else "")
            self.job_cmd = None
            self.job_started = time.time()
            self.job_finished = None
            self.job_rc = None
            self.job_running = True

        try:
            res_a = self._run_one_preset_unlocked(
                presets_map[pid_a], prompt, max_tokens, mode, fuse, trim_lm_head, reasoning_effort
            )
            res_b = None
            if pid_b:
                # Strictly serial: _ensure_loaded_unlocked unloads A before loading B
                res_b = self._run_one_preset_unlocked(
                    presets_map[pid_b], prompt, max_tokens, mode, fuse, trim_lm_head, reasoning_effort
                )
            with self.meta_lock:
                self.job_rc = 0
                self.job_finished = time.time()
                self.job_running = False
            exact_match = (res_a["text"] == res_b["text"]) if res_b is not None else None
            return 200, {"result_a": res_a, "result_b": res_b, "exact_match": exact_match}
        except Exception as exc:
            with self.meta_lock:
                self.job_rc = 1
                self.job_finished = time.time()
                self.job_running = False
            return 500, {"error": str(exc)}
        finally:
            self.gpu_lock.release()


STATE = HarnessState()


def build_whitelisted_command(body: Dict[str, Any]) -> Tuple[Optional[List[str]], Optional[str], Optional[str]]:
    presets_map = {p["id"]: p for p in get_presets()}
    preset_id = body.get("preset", "baseline")
    task = body.get("task", "bench_speed")
    if preset_id not in presets_map:
        return None, None, f"Unknown preset: {preset_id!r}"
    preset = presets_map[preset_id]
    if not preset["available"]:
        return None, None, f"Preset {preset_id!r} is not available locally."

    if task == "muse_bench":
        if preset["kind"] != "muse30b":
            return None, None, "muse_bench task requires the muse_glimmer_30b preset."
        mg_mode = body.get("muse_mode", "speed")
        if mg_mode not in ("smoke", "speed", "quality"):
            return None, None, f"Invalid muse_mode: {mg_mode!r}"
        cmd = [str(RUN_SH), "experiments/muse_glimmer_30b/bench.py", "--mode", mg_mode]
        if body.get("fuse"):
            cmd.append("--fuse")
        if body.get("trim_lm_head"):
            cmd.append("--trim-lm-head")
        effort = str(body.get("reasoning_effort", "low"))
        if effort in ("low", "medium", "high"):
            cmd += ["--reasoning-effort", effort]
        repeats = max(1, min(5, int(body.get("repeats", 1))))
        cmd += ["--repeats", str(repeats), "--prefill-repeats", str(repeats)]
        return cmd, f"Muse-Glimmer-30B · {mg_mode}", None

    script_map = {
        "check_correctness": "harness/check_correctness.py",
        "bench_speed": "harness/bench_speed.py",
        "eval_quality": "harness/eval_quality.py",
        "run_all": "harness/run_all.py",
    }
    if task not in script_map:
        return None, None, f"Unsupported task: {task!r}"
    if preset["kind"] != "qwen4b":
        return None, None, f"Preset {preset_id!r} uses the Muse-Glimmer benchmark task (muse_bench)."

    cmd = [str(RUN_SH), script_map[task]]
    if preset["runner"]:
        cmd += ["--runner", preset["runner"]]
        custom = (body.get("custom_runner_args") or "").strip()
        if custom:
            try:
                parsed = json.loads(custom)
                if not isinstance(parsed, dict):
                    return None, None, "custom_runner_args must be a JSON object."
                rargs = parsed
            except json.JSONDecodeError as exc:
                return None, None, f"Invalid custom_runner_args JSON: {exc}"
        else:
            rargs = preset["runner_args"]
        if rargs:
            cmd += ["--runner-args", json.dumps(rargs)]

    if task in ("bench_speed", "run_all"):
        repeats = max(1, min(5, int(body.get("repeats", 1))))
        prefill_repeats = max(1, min(5, int(body.get("prefill_repeats", repeats))))
        cmd += ["--repeats", str(repeats), "--prefill-repeats", str(prefill_repeats)]

    if task in ("eval_quality", "run_all"):
        raw_tasks = body.get("tasks", "math,knowledge,ppl")
        allowed = {"math", "knowledge", "ppl"}
        chosen = [t.strip() for t in str(raw_tasks).split(",") if t.strip() in allowed]
        if chosen:
            cmd += ["--tasks", ",".join(chosen)]

    if task in ("check_correctness", "run_all") and body.get("report_only"):
        cmd.append("--report-only")

    return cmd, f"{preset['name']} · {task}", None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            index_file = UI_DIR / "index.html"
            raw = index_file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if path == "/api/overview":
            rows, summary = parse_results_tsv()
            free_gb = shutil.disk_usage("/System/Volumes/Data").free / (1024 ** 3)
            harness_diff = _git_cmd(["diff", HARNESS_LOCK_COMMIT, "--", "harness/"])
            self._send_json(
                200,
                {
                    "system": {
                        "hardware": "Apple M2 Pro · 32 GB · ~200 GB/s",
                        "free_disk_gib": round(free_gb, 1),
                        "git_head": _git_cmd(["rev-parse", "--short", "HEAD"]) or "unknown",
                        "harness_lock_commit": HARNESS_LOCK_COMMIT,
                        "harness_locked": (harness_diff == ""),
                        "loaded_model": STATE.pg_preset_id,
                    },
                    "results": rows,
                    "summary": summary,
                    "presets": get_presets(),
                    "docs": list_docs(),
                },
            )
            return

        if path == "/api/doc":
            rel = (qs.get("path") or [""])[0]
            if not rel or not rel.endswith(".md"):
                self._send_json(400, {"error": "Invalid doc path."})
                return
            target = (REPO_ROOT / rel).resolve()
            allowed_roots = (RESULTS_DIR.resolve(), EXPERIMENTS_DIR.resolve())
            if not any(str(target).startswith(str(r) + "/") for r in allowed_roots) or not target.exists():
                self._send_json(404, {"error": "Document not found."})
                return
            self._send_json(200, {"path": rel, "content": target.read_text(encoding="utf-8", errors="replace")})
            return

        if path == "/api/status":
            self._send_json(200, STATE.status_dict())
            return

        if path.startswith("/api/jobs/") and path.endswith("/stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            last_seq = -1
            try:
                while True:
                    st = STATE.status_dict()
                    if st["seq"] != last_seq:
                        last_seq = st["seq"]
                        msg = f"data: {json.dumps(st)}\n\n".encode("utf-8")
                        self.wfile.write(msg)
                        self.wfile.flush()
                    if st["state"] == "idle" and last_seq >= 0:
                        break
                    time.sleep(0.35)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return

        self._send_json(404, {"error": f"Not found: {path}"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json()
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return

        if path == "/api/jobs/run":
            cmd, label, err = build_whitelisted_command(body)
            if err or cmd is None or label is None:
                self._send_json(400, {"error": err or "Bad request"})
                return
            ok, info = STATE.start_job(cmd, label)
            self._send_json(200 if ok else 409, info)
            return

        if path == "/api/jobs/cancel":
            self._send_json(200, STATE.cancel_job())
            return

        if path == "/api/playground/run":
            code, resp = STATE.run_playground(body)
            self._send_json(code, resp)
            return

        if path == "/api/playground/unload":
            ok = STATE.unload_playground()
            self._send_json(200 if ok else 409, {"unloaded": ok, "loaded_model": STATE.pg_preset_id})
            return

        self._send_json(404, {"error": f"Not found: {path}"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Local UI harness for mac-llm-limits")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"mac-llm-limits UI harness listening at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.server_close()


if __name__ == "__main__":
    main()

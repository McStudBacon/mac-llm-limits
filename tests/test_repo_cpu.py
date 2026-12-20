"""Fast pure-Python CPU unit tests for mac-llm-limits (zero MLX / GPU imports)."""

from __future__ import annotations

import ast
import csv
import json
import math
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _top_level_functions(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


class TestRepoStructure(unittest.TestCase):
    def test_runner_factories_exist(self) -> None:
        expected = {
            REPO_ROOT / "experiments/eagle3/runner.py": "create_runner",
            REPO_ROOT / "experiments/parallel_voting/runner.py": "build_runner",
            REPO_ROOT / "experiments/vocab_trim/runner.py": "build_runner",
        }
        for path, fn_name in expected.items():
            self.assertTrue(path.is_file(), f"Missing {path}")
            funcs = _top_level_functions(path)
            self.assertIn(fn_name, funcs, f"{path} missing {fn_name}()")

    def test_readme_runner_specs_valid(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        specs = re.findall(r"--runner\s+(experiments/[^\s:]+):([A-Za-z_][A-Za-z0-9_]*)", readme)
        self.assertGreaterEqual(len(specs), 2)
        for rel, fn_name in specs:
            funcs = _top_level_functions(REPO_ROOT / rel)
            self.assertIn(fn_name, funcs, f"README references missing {rel}:{fn_name}")

    def test_python_files_parse(self) -> None:
        targets = [
            REPO_ROOT / "experiments/eagle3/download.py",
            REPO_ROOT / "experiments/muse_glimmer_30b/download.py",
            REPO_ROOT / "experiments/muse_glimmer_30b/model.py",
            REPO_ROOT / "experiments/muse_glimmer_30b/nvfp4_kernels.py",
            REPO_ROOT / "experiments/muse_glimmer_30b/dflash2.py",
            REPO_ROOT / "experiments/muse_glimmer_30b/serving_engine.py",
            REPO_ROOT / "experiments/muse_glimmer_30b/bench.py",
            REPO_ROOT / "ui/server.py",
        ]
        for path in targets:
            self.assertTrue(path.is_file(), f"Missing {path}")
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_reproducibility_files_exist(self) -> None:
        self.assertTrue((REPO_ROOT / "requirements.txt").is_file())
        self.assertTrue((REPO_ROOT / "LICENSE").is_file())


class TestNVFP4LutMath(unittest.TestCase):
    def test_e4m3fn_lut_exact(self) -> None:
        src = (REPO_ROOT / "experiments/muse_glimmer_30b/nvfp4_kernels.py").read_text(encoding="utf-8")
        # Extract the generated E4M3_LUT builder via isolated exec (no mlx import)
        tree = ast.parse(src)
        fn_node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_build_e4m3_lut_metal"
        )
        mod = ast.Module(body=[fn_node], type_ignores=[])
        ns: dict = {"List": list}
        exec(compile(mod, "nvfp4_kernels.py", "exec"), ns)
        text = ns["_build_e4m3_lut_metal"]()
        nums = [float(tok.strip().rstrip("f")) for tok in text.split(",") if tok.strip()]
        self.assertEqual(len(nums), 256)
        for u in range(256):
            s = -1.0 if (u >> 7) else 1.0
            e = (u >> 3) & 0xF
            m = u & 0x7
            if e == 15 and m == 7:
                ref = 0.0
            elif e == 0:
                ref = s * (2.0 ** -6) * (m / 8.0)
            else:
                ref = s * (2.0 ** (e - 7)) * (1.0 + m / 8.0)
            self.assertTrue(math.isclose(nums[u], ref, rel_tol=1e-6, abs_tol=1e-9), f"Mismatch at 0x{u:02x}")
        self.assertEqual(nums[0x38], 1.0)
        self.assertEqual(nums[0x7E], 448.0)


class TestEvalAndResults(unittest.TestCase):
    def test_results_tsv_schema(self) -> None:
        tsv = REPO_ROOT / "results/results.tsv"
        with tsv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f, delimiter="\t"))
        self.assertGreaterEqual(len(rows), 10)
        self.assertEqual(
            rows[0], ["date", "track", "experiment", "git_commit", "metric", "value", "notes"]
        )
        for i, row in enumerate(rows[1:], 2):
            self.assertEqual(len(row), 7, f"results.tsv line {i} has {len(row)} columns")

    def test_muse_glimmer_json_artifacts(self) -> None:
        rdir = REPO_ROOT / "results/muse_glimmer_30b"
        expected = [
            "smoke_ref.json",
            "base_speed.json",
            "base_quality.json",
            "fuse_check.json",
            "fuse_speed.json",
            "fuse_trim_check.json",
            "fuse_trim_speed.json",
            "winner_speed_run2.json",
            "dflash2_check_v8.json",
            "dflash2_speed.json",
            "dflash2_speed_run2.json",
            "dflash2_quality.json",
        ]
        for fn in expected:
            p = rdir / fn
            self.assertTrue(p.is_file(), f"Missing {p}")
            json.loads(p.read_text(encoding="utf-8"))
        smoke = json.loads((rdir / "smoke_ref.json").read_text(encoding="utf-8"))
        self.assertEqual(len(smoke), 4)
        for item in smoke:
            self.assertEqual(len(item["token_ids_64"]), 64)

    def test_math_eval_set_composition(self) -> None:
        p = REPO_ROOT / "harness/eval_sets/math_reasoning.jsonl"
        with p.open("r", encoding="utf-8") as f:
            rows = [json.loads(l) for l in f]
        self.assertEqual(len(rows), 60)
        gsm = [r for r in rows if r["source"] == "gsm8k"]
        m500 = [r for r in rows if r["source"] == "math500"]
        self.assertEqual(len(gsm), 30)
        self.assertEqual(len(m500), 30)
        self.assertEqual(sorted({r.get("level") for r in m500}), [1, 2, 3, 4, 5])

    def test_math_extractor_and_grader(self) -> None:
        # Load pure-Python helpers from harness/eval_quality.py via AST (zero mlx import)
        src = (REPO_ROOT / "harness/eval_quality.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        keep = [
            n
            for n in tree.body
            if (
                isinstance(n, ast.FunctionDef)
                and n.name in {"extract_last_boxed", "extract_math_answer", "_clean_math_str", "parse_numeric_value", "grade_math"}
            )
        ]
        self.assertTrue(any(n.name == "extract_math_answer" for n in keep))
        self.assertTrue(any(n.name == "grade_math" for n in keep))
        from fractions import Fraction
        ns: dict = {"re": re, "Optional": object, "Tuple": object, "Fraction": Fraction, "math": math}
        # Include any module-level regex/helper assignments referenced
        assigns = [n for n in tree.body if isinstance(n, ast.Assign)]
        exec(compile(ast.Module(body=assigns + keep, type_ignores=[]), "eval_quality.py", "exec"), ns)
        extract = ns["extract_math_answer"]
        grade = ns["grade_math"]
        self.assertEqual(extract("Answer: \\boxed{785}"), "785")
        self.assertTrue(grade("5.00", "5"))
        self.assertTrue(grade("785", "785"))
        self.assertFalse(grade("784", "785"))


if __name__ == "__main__":
    unittest.main()

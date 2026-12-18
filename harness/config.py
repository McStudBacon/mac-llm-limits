"""Fixed configuration constants for the mac-llm-limits locked harness."""

from pathlib import Path

DEFAULT_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"

HARNESS_DIR = Path(__file__).resolve().parent
REPO_ROOT = HARNESS_DIR.parent
EVAL_SETS_DIR = HARNESS_DIR / "eval_sets"
REF_DIR = HARNESS_DIR / "reference"

SPEED_PROMPTS_PATH = EVAL_SETS_DIR / "speed_prompts.jsonl"
CORRECTNESS_PROMPTS_PATH = EVAL_SETS_DIR / "correctness_prompts.jsonl"
MATH_EVAL_PATH = EVAL_SETS_DIR / "math_reasoning.jsonl"
KNOWLEDGE_EVAL_PATH = EVAL_SETS_DIR / "general_knowledge.jsonl"
PPL_EVAL_PATH = EVAL_SETS_DIR / "perplexity_wikitext2.jsonl"

REF_GREEDY_PATH = REF_DIR / "greedy_outputs.json"
REF_LOGITS_PATH = REF_DIR / "ref_logits.npz"

# Speed benchmark constants
WARMUP_PROMPT_TOKENS = 64
WARMUP_MAX_TOKENS = 32
DECODE_MAX_TOKENS = 256
DECODE_REPEATS = 3
PREFILL_LENGTHS = (512, 2048)
PREFILL_GEN_TOKENS = 64
PREFILL_REPEATS = 3

# Quality eval constants
MATH_MAX_TOKENS = 512
PPL_SEQ_LEN = 512
PPL_NUM_CHUNKS = 64

# Correctness gate constants
CORRECTNESS_MAX_TOKENS = 64
CORRECTNESS_LOGIT_PROMPTS = 4
DEFAULT_MAX_ABS_TOL = 0.05
DEFAULT_KL_TOL = 1e-3

# Sampling seed for dataset preparation
PREP_SEED = 42

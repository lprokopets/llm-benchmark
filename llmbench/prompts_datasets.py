"""Dataset-sourced prompts with deterministic scorers (STAGING — not yet wired).

The hand-written 21-prompt suite saturates near 200/210 on frontier models. This
module adds harder, contamination-resistant items so scores spread. Each dataset
item becomes a prompt + a scorer that closes over the ground truth. Scoring is
exact-match (MCQ letter / integer) — NO LLM judge, fully deterministic.

Verified-loadable datasets (public, via `datasets`):
  - TIGER-Lab/MMLU-Pro             : 10-choice MCQ, broad hard reasoning
  - AI-MO/aimo-validation-aime     : 90 AIME problems, integer answers 0–999
  - Idavidrein/gpqa (gpqa_diamond) : 198 PhD-level science MCQ (access-granted)
Code-exec (opt-in via LLMBENCH_EXEC_PROMPTS=1):
  - evalplus/humanevalplus         : 164 problems, EvalPlus test oracle (pass@1)

SAFE DURING A RUN: nothing imports this module yet. Creating it does not affect
the live prompts.py / scorer.py. Wiring (below) is applied only after a run.

INTEGRATION (post-run):
  1) prompts.py :  from .prompts_datasets import build_extra
                   PROMPTS.extend(Prompt(*p[:3]) for p in build_extra())
  2) scorer.py  :  from .prompts_datasets import build_extra
                   for name,_,_,fn in build_extra(): SCORERS[name] = fn
  3) Enable with env  LLMBENCH_EXTRA_PROMPTS=1  (default OFF → zero impact).

build_extra() is memoized (loads datasets at most once per process) and gated,
so a normal run with the flag unset pays no cost.
"""

from __future__ import annotations

import os
import random
import re
import subprocess
import sys
import tempfile
from typing import Callable, Dict, List, Optional, Tuple

# A dataset item = (name, text, description, scorer_fn)
Item = Tuple[str, str, str, Callable[[str], int]]

LETTERS = "ABCDEFGHIJKLMNOP"

# Tunable sample sizes (per dataset). Keep modest so the suite stays scannable.
N_MMLU_PRO = 20
N_AIME = 20
N_GPQA = 20
N_HUMANEVAL = 20
SEED = 42

# Per-test execution cap for HumanEval+ (seconds). Prevents runaway model code.
EXEC_TIMEOUT = 12


# ── Answer extraction from free-form model output ────────────────────────────

# Match \boxed{X}, "answer: X", "answer is X", etc., for a single uppercase letter.
# The `\s+` before the captured letter prevents grabbing the 'i' in "answer is B".
_MC_EXPLICIT = re.compile(
    r"\\boxed\{\s*([A-Za-z])\s*\}|"                          # \boxed{B}
    r"(?:final answer|answer)(?:\s+is)?\s*[:=\-]?\s+\(?([A-Za-z])\)?",  # answer: B / (B) / answer is B
    re.IGNORECASE,
)


def extract_mcq(text: str, n_choices: int = 10) -> Optional[str]:
    """Pull the model's committed choice letter (A..) from a free-form response.
    Prefers an explicit 'Answer: X' / \\boxed{X}; falls back to the last
    standalone valid letter token (models usually end with the answer)."""
    valid = set(LETTERS[:n_choices])
    explicit = []
    for m in _MC_EXPLICIT.finditer(text):
        ltr = (m.group(1) or m.group(2)).upper()
        if ltr in valid:
            explicit.append(ltr)
    if explicit:
        return explicit[-1]
    standalone = [t for t in re.findall(r"\b([A-Z])\b", text) if t in valid]
    return standalone[-1] if standalone else None


# Match \boxed{42}, "answer: 42", "= 42", for an integer.
_INT_EXPLICIT = re.compile(
    r"\\boxed\{\s*(-?\d+)\s*\}|"
    r"(?:final answer|answer)\s*[:\-]?\s*\$?\s*(-?\d+)",
    re.IGNORECASE,
)


def extract_int(text: str) -> Optional[int]:
    """Pull a final integer answer (AIME). Prefers explicit cues; falls back to
    the last integer token in the text."""
    for m in _INT_EXPLICIT.finditer(text):
        v = m.group(1) if m.group(1) is not None else m.group(2)
        if v is not None:
            last = int(v)
    if "last" in dir():  # explicit cue found
        return last  # type: ignore[name-defined]
    nums = re.findall(r"-?\d+", text)
    return int(nums[-1]) if nums else None


# ── Scorer factories (close over ground truth) ───────────────────────────────

def _mcq_scorer(correct: str, n_choices: int = 10) -> Callable[[str], int]:
    def score(text: str) -> int:
        return 10 if extract_mcq(text, n_choices) == correct.upper() else 0
    score.__name__ = f"score_mcq_{correct}"
    return score


def _int_scorer(correct: int) -> Callable[[str], int]:
    def score(text: str) -> int:
        v = extract_int(text)
        return 10 if (v is not None and v == correct) else 0
    score.__name__ = f"score_int_{correct}"
    return score


# ── Dataset loaders ──────────────────────────────────────────────────────────

def _mmlu_pro(n: int, seed: int) -> List[Item]:
    from datasets import load_dataset
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="validation")
    order = list(range(len(ds)))
    random.Random(seed).shuffle(order)
    items: List[Item] = []
    for i in order[:n]:
        row = ds[i]
        opts = row["options"]
        letters = LETTERS[: len(opts)]
        choices = "\n".join(f"{l}) {o}" for l, o in zip(letters, opts))
        correct = row["answer"]  # already a letter
        text = (
            f"{row['question']}\n\n{choices}\n\n"
            "Reason step by step, then end your response with a line EXACTLY in "
            "the form: Answer: <letter>"
        )
        name = f"mmlupro_{i:04d}"
        cat = row.get("category", "?")
        items.append((name, text, f"MMLU-Pro ({cat})", _mcq_scorer(correct, len(opts))))
    return items


def _aime(n: int, seed: int) -> List[Item]:
    from datasets import load_dataset
    ds = load_dataset("AI-MO/aimo-validation-aime", split="train")
    order = list(range(len(ds)))
    random.Random(seed + 1).shuffle(order)
    items: List[Item] = []
    for i in order[:n]:
        row = ds[i]
        try:
            correct = int(row["answer"])
        except (ValueError, TypeError):
            continue  # skip non-integer (rare; AIME answers are 0–999 ints)
        text = (
            f"{row['problem']}\n\n"
            "This is an AIME problem; the answer is an integer between 0 and 999. "
            "Reason step by step, then end your response with a line EXACTLY in "
            "the form: Answer: <integer>"
        )
        name = f"aime_{i:03d}"
        items.append((name, text, "AIME (competition math)", _int_scorer(correct)))
    return items


def _gpqa_diamond(n: int, seed: int) -> List[Item]:
    """GPQA Diamond (PhD-level science, 4-choice MCQ). Correct + 3 distractors are
    stored separately, so we shuffle them into A–D deterministically per item and
    track which letter the correct option lands on."""
    from datasets import load_dataset
    ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
    order = list(range(len(ds)))
    random.Random(seed + 3).shuffle(order)
    items: List[Item] = []
    for i in order[:n]:
        row = ds[i]
        opts_text = [str(row["Correct Answer"]), str(row["Incorrect Answer 1"]),
                     str(row["Incorrect Answer 2"]), str(row["Incorrect Answer 3"])]
        rng = random.Random(seed * 1_000_003 + i)  # deterministic per-item shuffle
        idxs = [0, 1, 2, 3]
        rng.shuffle(idxs)
        shuffled = [opts_text[k] for k in idxs]
        correct_letter = LETTERS[idxs.index(0)]  # opts_text[0] is the correct answer
        choices = "\n".join(f"{l}) {o}" for l, o in zip(LETTERS[:4], shuffled))
        domain = row.get("High-level domain") or "?"
        text = (
            f"{row['Question']}\n\n{choices}\n\n"
            "Reason step by step, then end your response with a line EXACTLY in "
            "the form: Answer: <letter>"
        )
        name = f"gpqa_{i:03d}"
        items.append((name, text, f"GPQA Diamond ({domain})", _mcq_scorer(correct_letter, 4)))
    return items


# ── Code-exec scoring (HumanEval+ / EvalPlus) ────────────────────────────────
# ⚠️ Runs MODEL-GENERATED code in a subprocess. Gated behind a SEPARATE env flag
#    (LLMBENCH_EXEC_PROMPTS=1) so it is opt-in. Subprocess + timeout gives
#    isolation; tests are the official EvalPlus oracle (assert-based, pass/fail).

_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _extract_code_block(text: str) -> str:
    """Take the last fenced ```python block; fall back to the whole text.
    NOTE: do NOT .strip() — leading indentation is meaningful for body-style
    completions (HumanEval convention). Only rstrip trailing whitespace."""
    blocks = _FENCE.findall(text)
    return blocks[-1].rstrip() if blocks else text


def _build_program(prompt: str, completion: str, test: str, entry_point: str) -> str:
    """Assemble the runnable program. If the model returned the full `def`, use
    it directly; otherwise (body-style) prepend the prompt (signature+docstring)."""
    if re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", completion):
        return f"{completion}\n{test}\ncheck({entry_point})\n"
    return f"{prompt}\n{completion}\n{test}\ncheck({entry_point})\n"


def _code_scorer(prompt: str, test: str, entry_point: str) -> Callable[[str], int]:
    """pass@1 (0/10): exec the program in a subprocess, pass iff exit 0."""
    def score(text: str) -> int:
        completion = _extract_code_block(text)
        if not completion.strip():
            return 0
        program = _build_program(prompt, completion, test, entry_point)
        path = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
                f.write(program)
                path = f.name
            r = subprocess.run([sys.executable, path], capture_output=True,
                               timeout=EXEC_TIMEOUT)
            return 10 if r.returncode == 0 else 0
        except Exception:
            return 0
        finally:
            if path:
                try:
                    os.unlink(path)
                except OSError:
                    pass
    score.__name__ = f"score_humaneval_{entry_point}"
    return score


def _humaneval_plus(n: int, seed: int) -> List[Item]:
    from datasets import load_dataset
    ds = load_dataset("evalplus/humanevalplus", split="test")
    order = list(range(len(ds)))
    random.Random(seed + 2).shuffle(order)
    items: List[Item] = []
    for i in order[:n]:
        row = ds[i]
        entry = row["entry_point"]
        prompt = row["prompt"]
        test = row["test"]
        text = (
            f"Complete the following Python function so it passes its tests. "
            f"Output ONLY the code (the function body / full function), no prose.\n\n"
            f"{prompt}"
        )
        tid = str(row.get("task_id", i)).replace("/", "_")
        name = f"humaneval_{tid}"
        items.append((name, text, "HumanEval+ (code, exec-graded)",
                      _code_scorer(prompt, test, entry)))
    return items


# ── Grouping (for scorecard aggregation) ─────────────────────────────────────

DATASET_LABELS: Dict[str, str] = {
    "mmlupro": "MMLU-Pro",
    "aime": "AIME",
    "gpqa": "GPQA Diamond",
    "humaneval": "HumanEval+",
}


def group_of(name: str) -> str:
    """Dataset prefix for a prompt name (e.g. 'gpqa_118' -> 'gpqa'), else 'core'."""
    for pre in DATASET_LABELS:
        if name == pre or name.startswith(pre + "_"):
            return pre
    return "core"


# ── Build + register ─────────────────────────────────────────────────────────

def build_extra(samples: Optional[Dict[str, int]] = None,
                include_exec: bool = False) -> List[Item]:
    """Build dataset-sourced items. Pure (no env, no memoize); the CLI decides
    whether/when to call register_extra(). `samples` overrides the N_* defaults."""
    samples = samples or {}
    specs = [
        ("mmlu_pro", _mmlu_pro, N_MMLU_PRO),
        ("aime", _aime, N_AIME),
        ("gpqa", _gpqa_diamond, N_GPQA),
    ]
    if include_exec:
        specs.append(("humaneval", _humaneval_plus, N_HUMANEVAL))
    items: List[Item] = []
    for key, loader, default_n in specs:
        try:
            items.extend(loader(samples.get(key, default_n), SEED))
        except Exception as e:  # don't let one dataset failure kill the bench
            print(f"  [prompts_datasets] {key} failed: {e}")
    return items


def register_extra(samples: Optional[Dict[str, int]] = None,
                   include_exec: bool = False) -> int:
    """Extend PROMPTS + SCORERS with dataset items. Idempotent. Returns count added.
    Called by the CLI from config (see cli._register_extra_prompts)."""
    from .prompts import PROMPTS, Prompt
    from .scorer import SCORERS
    existing = {p.name for p in PROMPTS}
    added = 0
    for name, text, desc, fn in build_extra(samples=samples, include_exec=include_exec):
        if name in existing:
            continue
        PROMPTS.append(Prompt(name=name, text=text, description=desc))
        SCORERS[name] = fn
        existing.add(name)
        added += 1
    return added


def names() -> List[str]:
    return [it[0] for it in build_extra()]

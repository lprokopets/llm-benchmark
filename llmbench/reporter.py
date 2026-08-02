"""Report generation — quality + latency scorecard."""

import json
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from .prompts import PROMPTS
from .tester import TestResult


# ── Model size on disk ────────────────────────────────────────────────────────

_MODEL_PATH_MAP = {
    "qwen36-35b-dflash": "qwen36-35b-a3b-mlx-4bit",
    "ternary-bonsai-8b": "ternary-bonsai-8b",
    "qwen36-27b-mlx": "qwen36-27b-mlx-4bit",
    "qwen36-27b-paro": "qwen36-27b-paro",
    "qwen36-27b-ud-mlx": "qwen36-27b-ud-mlx-4bit",
    "qwen36-27b-text-mlx": "qwen36-27b-text-mlx-4bit",
    "qwen36-27b-text-flat": "qwen36-27b-text-flat-mlx",
    "qwen36-27b-text-mxfp4": "qwen36-27b-text-mxfp4-mlx",
    "qwen36-27b-optiq": None,  # HF: mlx-community/Qwen3.6-27B-OptiQ-4bit
    "qwen36-27b-gguf": "Qwen3.6-27B-Q4_K_M.gguf",
    "qwen36-27b-swift": "qwen36-27b-text-mlx-4bit",
    "carnice-v2-27b-mlx": "carnice-v2-27b-mlx",
    "qwen3-coder-next": None,  # HF: lmstudio-community/Qwen3-Coder-Next-MLX-4bit
    "qwen3-0.6b": "Qwen3-0.6B-Q4_K_M.gguf",
    "qwen3-1.7b": "Qwen3-1.7B-Q4_K_M.gguf",
    "qwen3-4b-mlx": "Qwen3-4B-mlx-4bit",
}

_size_cache: Dict[str, Optional[str]] = {}


def _get_model_size(base_dir: str, model_name: str) -> str:
    """Get model size on disk (e.g. '19 GB'). Returns '-' if unknown."""
    if model_name in _size_cache:
        return _size_cache[model_name] or "-"

    rel_path = _MODEL_PATH_MAP.get(model_name)
    if not rel_path:
        _size_cache[model_name] = None
        return "-"

    full_path = Path(base_dir) / "models" / rel_path
    if not full_path.exists():
        # Check if it's a symlink
        gguf_check = Path(base_dir) / "models" / rel_path
        if not gguf_check.exists() and gguf_check.is_symlink():
            target = gguf_check.resolve()
            if target.exists():
                full_path = target
            else:
                _size_cache[model_name] = None
                return "-"
        else:
            _size_cache[model_name] = None
            return "-"

    try:
        result = subprocess.run(
            ["du", "-shL", str(full_path)],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            size = result.stdout.split()[0]
            _size_cache[model_name] = size
            return size
    except Exception:
        pass

    _size_cache[model_name] = None
    return "-"


# ── Loading results ──────────────────────────────────────────────────────────

def _run_date(dir_name: str) -> str:
    """'quality_20260702_022427' -> '2026-07-02' (best-effort)."""
    s = dir_name.replace("quality_", "")
    try:
        return f"{s[0:4]}-{s[4:6]}-{s[6:8]}"
    except Exception:
        return dir_name


def _row_attrs(name: str, model_matrix: Optional[dict], models_by_name: Optional[dict]) -> dict:
    """Structured attrs for one model row: {sd, think, tq, kc, card}.
    sd/tq/kc from the model_matrix map; think/card derived from ModelConfig."""
    m = (model_matrix or {}).get(name, {})
    sd = m.get("sd", "none")
    tq = bool(m.get("tq", False))
    kc = m.get("kc", "none")
    cfg = (models_by_name or {}).get(name)
    think = {True: "on", False: "off"}.get(getattr(cfg, "thinking", None), "def")
    card = "yes" if getattr(cfg, "sampling", None) is not None else "no"
    return {
        "sd": sd if sd != "none" else "-",
        "think": think,
        "tq": "✓" if tq else "-",
        "kc": kc if (kc and kc != "none") else "-",
        "card": card,
    }


def load_all_results(results_dir: str) -> Dict[str, Dict[str, dict]]:
    """
    Load results from all quality_* runs, keyed by model name.
    Returns {model_name: {prompt_name: {score, elapsed, tok_per_sec, _run, ...}}}
    Uses the LATEST score for each model+prompt combination. Each entry is tagged
    with `_run` (the YYYY-MM-DD of its source run) so per-model run date is derivable.
    """
    results_dir = Path(results_dir)
    if not results_dir.exists():
        return {}

    all_results: Dict[str, Dict[str, dict]] = {}

    for run_dir in sorted(results_dir.glob("quality_*")):
        rdate = _run_date(run_dir.name)
        for model_dir in run_dir.iterdir():
            if not model_dir.is_dir():
                continue
            model_name = model_dir.name
            if model_name not in all_results:
                all_results[model_name] = {}

            for json_file in model_dir.glob("*.json"):
                try:
                    data = json.loads(json_file.read_text())
                    prompt_name = data.get("prompt", json_file.stem)
                    data["_run"] = rdate
                    all_results[model_name][prompt_name] = data
                except Exception:
                    pass

    return all_results


def latest_metrics_by_model(results_dir: str) -> Dict[str, Optional[dict]]:
    """
    Per-model latest benchmark metrics for the model roster view.
    Reuses load_all_results (most-recent result per model+prompt across all runs),
    so each model shows its own last-known numbers even if runs were partial.
    Returns {model_name: {tok_per_sec, wall, score, max_score, tests_run, date} | None}.
    """
    all_data = load_all_results(results_dir)
    out: Dict[str, Optional[dict]] = {}
    for model_name, model_data in all_data.items():
        valid = [d for d in model_data.values()
                 if d.get("elapsed", 0) > 0 and not d.get("error")]
        if valid:
            dates = [d.get("_run", "") for d in valid if d.get("_run")]
            out[model_name] = {
                "tok_per_sec": sum(d.get("tok_per_sec", 0) for d in valid) / len(valid),
                "wall": sum(d.get("elapsed", 0) for d in valid),
                "score": sum(d.get("score", 0) for d in valid),
                "max_score": len(model_data) * 10,  # ALL prompts (errored count as 0)
                "tests_run": len(valid),
                "date": max(dates) if dates else None,
            }
        else:
            out[model_name] = None
    return out


# ── Running scorecard (all results to date) ──────────────────────────────────

def generate_running_scorecard(results_dir: str, model_matrix: Optional[dict] = None, models_by_name: Optional[dict] = None) -> str:
    """Generate a running scorecard across ALL results to date."""
    all_data = load_all_results(results_dir)
    if not all_data:
        return "No results found."

    prompt_names = [p.name for p in PROMPTS]
    model_names = sorted(all_data.keys())

    lines = []
    lines.append("# Running Scorecard (All Results to Date)")
    lines.append("")
    lines.append("Scores are from the most recent run for each model+prompt combination.")
    lines.append("")

    # ── Quality Table ──
    lines.append("## Quality Scores (0-10)")
    lines.append("")

    header = "| Test | " + " | ".join(model_names) + " |"
    sep = "|" + "------|" * (len(model_names) + 1)
    lines.append(header)
    lines.append(sep)

    for pname in prompt_names:
        row = f"| {pname} |"
        for mname in model_names:
            entry = all_data.get(mname, {}).get(pname)
            score = entry.get("score", "-") if entry else "-"
            if isinstance(score, int):
                if score >= 9:
                    row += f" **{score}** |"
                elif score <= 3:
                    row += f" *{score}* |"
                else:
                    row += f" {score} |"
            else:
                row += " - |"
        lines.append(row)

    total_row = "| **Total** |"
    for mname in model_names:
        scores = [all_data[mname].get(p, {}).get("score", 0) for p in prompt_names]
        total = sum(s for s in scores if isinstance(s, int))
        max_total = len(prompt_names) * 10
        total_row += f" **{total}/{max_total}** |"
    lines.append(total_row)
    lines.append("")

    # ── Model Matrix (structured: SD / Think / TQ / KC / Card + metrics + date) ──
    lines.append("## Model Matrix")
    lines.append("")
    lines.append("| Model | SD | Think | TQ | KC | Card | Wall | tok/s | Score | Date |")
    lines.append("|-------|----|-------|----|----|------|------|-------|-------|------|")

    for mname in model_names:
        model_data = all_data[mname]
        valid = [d for d in model_data.values() if d.get("elapsed", 0) > 0 and not d.get("error")]
        all_entries = list(model_data.values())
        a = _row_attrs(mname, model_matrix, models_by_name)
        if valid:
            avg_tps = sum(d.get("tok_per_sec", 0) for d in valid) / len(valid)
            total_wall = sum(d.get("elapsed", 0) for d in all_entries)
            total_score = sum(d.get("score", 0) for d in valid)
            max_score = len(valid) * 10
            dates = [d.get("_run", "") for d in valid if d.get("_run")]
            date_s = max(dates) if dates else "-"
            wall_str = f"{total_wall/60:.1f}m" if total_wall >= 60 else f"{total_wall:.0f}s"
            lines.append(f"| {mname} | {a['sd']} | {a['think']} | {a['tq']} | {a['kc']} | {a['card']} | {wall_str} | {avg_tps:.1f} | {total_score}/{max_score} | {date_s} |")
        else:
            total_wall = sum(d.get("elapsed", 0) for d in all_entries) if all_entries else 0
            wall_str = f"{total_wall:.0f}s" if total_wall > 0 else "-"
            lines.append(f"| {mname} | {a['sd']} | {a['think']} | {a['tq']} | {a['kc']} | {a['card']} | {wall_str} | - | - | - |")
    lines.append("")

    # ── Per-Model Detail ──
    lines.append("## Per-Model Detail")
    lines.append("")
    for mname in model_names:
        model_data = all_data[mname]
        scores = {p: model_data.get(p, {}).get("score", "-") for p in prompt_names}
        valid_scores = [s for s in scores.values() if isinstance(s, int)]
        total = sum(valid_scores) if valid_scores else 0
        lines.append(f"### {mname} — {total}/{len(prompt_names)*10}")
        lines.append("")
        for pname in prompt_names:
            entry = model_data.get(pname, {})
            score = entry.get("score", "-")
            elapsed = entry.get("elapsed", 0)
            tps = entry.get("tok_per_sec", 0)
            tok = entry.get("output_tokens", 0)
            error = entry.get("error", "")
            if error:
                lines.append(f"- **{pname}**: *error* — {error[:100]}")
            else:
                lines.append(f"- **{pname}**: {score}/10 ({tok} tok, {elapsed:.1f}s, {tps:.1f} tok/s)")
        lines.append("")

    return "\n".join(lines)


# ── Single-run scorecard ─────────────────────────────────────────────────────

def generate_scorecard(
    results: Dict[str, List[TestResult]],
    model_descriptions: Dict[str, str] = None,
    model_providers: Dict[str, str] = None,
    base_dir: str = None,
    model_matrix: Optional[dict] = None,
    models_by_name: Optional[dict] = None,
) -> str:
    """Generate a markdown scorecard from test results."""
    model_descriptions = model_descriptions or {}
    model_providers = model_providers or {}
    prompt_names = [p.name for p in PROMPTS]
    model_names = list(results.keys())

    lines = []
    lines.append("# LLM Quality + Latency Scorecard")
    lines.append(f"**Date:** $DATE")
    lines.append("")

    # ── Summary Table (structured: SD / Think / TQ / KC / Card + metrics) ──
    lines.append("## Summary")
    lines.append("")
    lines.append("| Model | SD | Think | TQ | KC | Card | Wall | tok/s | Score |")
    lines.append("|-------|----|-------|----|----|------|------|-------|-------|")

    for mname in model_names:
        model_results = results.get(mname, [])
        valid = [r for r in model_results if r.response.error is None and r.response.elapsed > 0]
        a = _row_attrs(mname, model_matrix, models_by_name)
        if valid:
            total_wall = sum(r.response.elapsed for r in model_results)
            avg_tps = sum(r.response.tok_per_sec for r in valid) / len(valid)
            total_score = sum(r.score for r in model_results)
            max_score = len(model_results) * 10
            wall_str = f"{total_wall/60:.1f}m" if total_wall >= 60 else f"{total_wall:.0f}s"
            lines.append(f"| {mname} | {a['sd']} | {a['think']} | {a['tq']} | {a['kc']} | {a['card']} | {wall_str} | {avg_tps:.1f} | **{total_score}/{max_score}** |")
        else:
            total_wall = sum(r.response.elapsed for r in model_results)
            wall_str = f"{total_wall/60:.1f}m" if total_wall >= 60 else (f"{total_wall:.0f}s" if total_wall > 0 else "-")
            total_score = sum(r.score for r in model_results)
            lines.append(f"| {mname} | {a['sd']} | {a['think']} | {a['tq']} | {a['kc']} | {a['card']} | {wall_str} | - | **{total_score}** |")

    lines.append("")

    # ── Dataset Accuracy (only when dataset-sourced prompts are present) ──
    try:
        from .prompts_datasets import group_of, DATASET_LABELS
        all_names = {r.prompt_name for mres in results.values() for r in mres}
        groups_present = sorted(
            {group_of(n) for n in all_names} - {"core"},
            key=lambda g: DATASET_LABELS.get(g, g),
        )
        if groups_present:
            lines.append("## Dataset Accuracy")
            lines.append("")
            header = "| Model | " + " | ".join(DATASET_LABELS.get(g, g) for g in groups_present) + " |"
            sep = "|" + "------|" * (len(groups_present) + 1)
            lines += [header, sep]
            for mname in model_names:
                gscores: Dict[str, list] = {}
                for r in results.get(mname, []):
                    g = group_of(r.prompt_name)
                    if g != "core":
                        gscores.setdefault(g, []).append(r.score)
                row = f"| {mname} |"
                for g in groups_present:
                    s = gscores.get(g, [])
                    if s:
                        correct = sum(1 for x in s if x >= 10)
                        row += f" {correct}/{len(s)} ({correct/len(s)*100:.0f}%) |"
                    else:
                        row += " - |"
                lines.append(row)
            lines.append("")
    except Exception:
        pass

    # ── Quality Scores Table ──
    lines.append("## Quality Scores (0-10 per test)")
    lines.append("")

    header = "| Test | " + " | ".join(model_names) + " |"
    sep = "|" + "------|" * (len(model_names) + 1)
    lines.append(header)
    lines.append(sep)

    for pname in prompt_names:
        row = f"| {pname} |"
        for mname in model_names:
            model_results = results.get(mname, [])
            score = next((r.score for r in model_results if r.prompt_name == pname), None)
            if score is None:
                row += " - |"
            elif score >= 9:
                row += f" **{score}** |"
            elif score <= 3:
                row += f" *{score}* |"
            else:
                row += f" {score} |"
        lines.append(row)

    total_row = "| **Total** |"
    for mname in model_names:
        model_results = results.get(mname, [])
        total = sum(r.score for r in model_results)
        max_total = len(prompt_names) * 10
        total_row += f" **{total}/{max_total}** |"
    lines.append(total_row)
    lines.append("")

    # ── Full Responses ──
    lines.append("## Full Responses")
    lines.append("")

    for pname in prompt_names:
        lines.append(f"### {pname.upper()}")
        lines.append("")
        for mname in model_names:
            model_results = results.get(mname, [])
            r = next((x for x in model_results if x.prompt_name == pname), None)
            if not r:
                continue

            tok = r.response.output_tokens
            s = r.score
            elapsed = r.response.elapsed
            tps = r.response.tok_per_sec

            lines.append(f"<details><summary><b>{mname}</b> — score: {s}/10, {tok} tokens, {elapsed:.1f}s, {tps:.1f} tok/s</summary>")
            lines.append("")
            lines.append("```")
            content = r.response.content
            if r.response.error:
                content = f"ERROR: {r.response.error}"
            lines.append(content[:1500] + ("..." if len(content) > 1500 else ""))
            lines.append("```")
            lines.append("</details>")
            lines.append("")

    return "\n".join(lines)

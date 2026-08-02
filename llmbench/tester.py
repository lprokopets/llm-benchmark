"""Test runner — executes quality + latency tests against models."""

import json
import os
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .prompts import Prompt, PROMPTS, get_prompt
from .scorer import SCORERS
from .providers import ModelConfig, ProviderConfig, ModelResponse, call_model, check_health

PORT_TO_SERVE_TARGET = {
    8099: "dflash",
    8110: "qwen36-35b-mlx",
    8109: "qwen36-35b-vlm",
    8113: "gemma4-26b",
    8116: "gemma4-26b-mtp",
    8117: "gemma4-26b-qat",
    8129: "gemma4-26b-qat-mtp",
    8156: "gemma4-26b-qat5-mtp",
    8130: "gemma4-26b-mtp-kvq",
    8133: "ornith-35b-mlx",
    8134: "ornith-35b-kvquant",
    8135: "ornith-35b-mtplx",
    8139: "qwen36-27b-mtp",
    8144: "qwen36-27b-dflash",
    8154: "qwen36-27b-mtplx",
    8158: "qwen36-27b-tcap-mtp",
    8159: "qwen36-27b-tcap-dflash",
    8140: "gemma4-31b-mlx",
    8142: "gemma4-12b-qat",
    8153: "gemma4-12b-qat-mtp",
    8143: "gemma4-31b-dflash",
    8145: "gemma4-26b-dflash",
    8146: "gemma4-26b-mlx5",
    8148: "qwopus-35b-coder-mlx",
    8160: "laguna-xs",
    8161: "laguna-xs-dflash",
    8149: "gemma4-e2b-qat",
    8150: "gemma4-e4b-qat",
    8151: "gemma4-e2b-qat-mtp",
    8152: "gemma4-e4b-qat-mtp",
    8125: "gemma4-26b-kvquant",
    8126: "gemma4-12b-mtp",
    8127: "lfm2-8b",
    8128: "diffusion-gemma",
    8124: "gemma4-31b-eagle3",
    8157: "gemma4-31b-qat-mtp",
    8103: "qwen36-27b-vlm",
    8104: "qwen36-27b-text",
    8106: "qwen36-27b-mxfp4",
    8107: "optiq",
    8112: "coder",
    8114: "paro",
    8115: "ud-mlx",
    8162: "nanbeige42-3b",
}


def _serve_cmd(base_dir: Path, *args: str, timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(base_dir / "serve.sh"), *args],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout,
    )


def _start_server(base_dir: Path, model: ModelConfig) -> bool:
    target = PORT_TO_SERVE_TARGET.get(model.port)
    if not target:
        return False
    try:
        r = _serve_cmd(base_dir, "start", target, timeout=600)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        print(f"    [timeout] {model.name} did not start in 600s")
        return False


def _stop_server(base_dir: Path, model: ModelConfig) -> None:
    target = PORT_TO_SERVE_TARGET.get(model.port)
    if not target:
        return
    try:
        _serve_cmd(base_dir, "stop", target, timeout=30)
    except subprocess.TimeoutExpired:
        pass


def _stop_all_managed(base_dir: Path) -> None:
    try:
        _serve_cmd(base_dir, "stop", timeout=30)
    except subprocess.TimeoutExpired:
        pass
    time.sleep(2)


def _warn_memory_pressure() -> None:
    """Pre-flight: warn (don't block) if macOS memory pressure looks high.
    Heavy sessions accumulate swap + exhaust free pages, which silently halves
    model tok/s (measured: qwen36-35b-vlm 70→35 tok/s with ~10 GB swap + <0.1 GB
    free). Suggests `sudo purge`. No-op if probes fail or on non-macOS."""
    import re as _re
    import subprocess as _sp
    try:
        swap = _sp.run(["sysctl", "-n", "vm.swapusage"], capture_output=True,
                       text=True, timeout=5).stdout
        sm = _re.search(r"used\s*=\s*([\d.]+)\s*([KMGT])", swap)
        swap_gb = (float(sm.group(1)) * {"K": 1e-6, "M": 1e-3, "G": 1.0, "T": 1e3}[sm.group(2)]
                   if sm else 0.0)
        vmstat = _sp.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        fm = _re.search(r"Pages free:\s+(\d+)", vmstat)
        free_gb = int(fm.group(1)) * 16384 / 1e9 if fm else None  # arm64 16K pages
    except Exception:
        return
    if swap_gb >= 4.0 or (free_gb is not None and free_gb < 1.5):
        msg = f"  [mem] {swap_gb:.1f} GB swap used"
        if free_gb is not None:
            msg += f", ~{free_gb:.2f} GB free pages"
        msg += " — high memory pressure can halve tok/s. Run `sudo purge` (or reboot) for clean numbers."
        print(msg)


def _purge_and_report() -> None:
    """Between models: attempt `sudo -n purge` (non-interactive; only works if
    sudo is cached — e.g. launched via `sudo ./bench-purge.sh` or a recent sudo).
    Reports before→after swap + free pages on success; reports current state on
    failure if swap is notable. Silent no-op if sudo isn't cached and swap is low."""
    import re as _re
    import subprocess as _sp

    def _mem():
        try:
            swap = _sp.run(["sysctl", "-n", "vm.swapusage"], capture_output=True,
                           text=True, timeout=5).stdout
            sm = _re.search(r"used\s*=\s*([\d.]+)\s*([KMGT])", swap)
            swap_gb = (float(sm.group(1)) * {"K": 1e-6, "M": 1e-3, "G": 1.0, "T": 1e3}[sm.group(2)]
                       if sm else 0.0)
            vmstat = _sp.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
            fm = _re.search(r"Pages free:\s+(\d+)", vmstat)
            free_gb = int(fm.group(1)) * 16384 / 1e9 if fm else 0.0
            return swap_gb, free_gb
        except Exception:
            return 0.0, 0.0

    before_swap, before_free = _mem()
    try:
        r = _sp.run(["sudo", "-n", "purge"], capture_output=True, timeout=60, text=True)
    except Exception:
        return
    if r.returncode == 0:
        after_swap, after_free = _mem()
        print(f"  [purge] swap {before_swap:.1f}→{after_swap:.1f} GB, "
              f"free {before_free:.1f}→{after_free:.1f} GB")
    elif before_swap >= 1.0:
        print(f"  [mem] {before_swap:.1f} GB swap, {before_free:.1f} GB free "
              f"(sudo not cached — purge skipped; run `sudo -v` to cache)")


@dataclass
class TestResult:
    prompt_name: str
    model_name: str
    score: int
    response: ModelResponse


def run_test(
    model: ModelConfig,
    provider: ProviderConfig,
    prompt: Prompt,
    max_tokens: int = 4096,
    sampling: Optional[Dict] = None,
    timeout: float = 300,
) -> TestResult:
    """Run a single prompt against a single model and score it."""
    messages = [{"role": "user", "content": prompt.text}]
    response = call_model(provider, model, messages, max_tokens, sampling, timeout=timeout)

    # Score
    scorer = SCORERS.get(prompt.name)
    score = scorer(response.content) if scorer and not response.error else 0

    return TestResult(
        prompt_name=prompt.name,
        model_name=model.name,
        score=score,
        response=response,
    )


def run_tests(
    models: List[ModelConfig],
    providers: Dict[str, ProviderConfig],
    prompt_names: Optional[List[str]] = None,
    max_tokens: int = 4096,
    temperature: float = 0.3,
    timeout: float = 300,
    base_dir: Optional[str] = None,
    results_dir: Optional[str] = None,
    run_name: Optional[str] = None,
) -> Dict[str, List[TestResult]]:
    """
    Run selected prompts against selected models.
    Local models are loaded one at a time to fit in memory.
    Returns {model_name: [TestResult, ...]}.
    """
    prompts = [get_prompt(n) for n in (prompt_names or [p.name for p in PROMPTS])]
    _warn_memory_pressure()   # macOS: warn if swap/free-pages look poisoned (silently halves tok/s)
    results: Dict[str, List[TestResult]] = {}

    local_models = [m for m in models if m.type == "local"]
    cloud_models = [m for m in models if m.type != "local"]
    managed_ports = {m.port for m in local_models if m.port in PORT_TO_SERVE_TARGET}
    _base = Path(base_dir) if base_dir else None

    def _checkpoint(label: str = "") -> None:
        """Incremental save so a mid-run cancel keeps completed models on disk.
        Reuses run_name so every checkpoint lands in the same run dir."""
        if results_dir and run_name and results:
            try:
                save_results(results, results_dir, run_name)
                print(f"  [checkpoint] saved {len(results)} model(s){label}")
            except Exception as e:
                print(f"  [checkpoint] save failed: {e}")

    if managed_ports and _base:
        print("  Stopping all local servers for sequential loading...")
        _stop_all_managed(_base)

    try:
        for model in cloud_models:
            provider = providers.get(model.provider)
            if not provider:
                print(f"  [skip] {model.name}: unknown provider '{model.provider}'")
                continue
            from .providers import resolve_api_key
            key = resolve_api_key(provider)
            if not key or key == "not-needed":
                print(f"  [skip] {model.name}: no API key ({provider.api_key_env})")
                continue
            _sampling = {"temperature": temperature}
            if getattr(model, "temperature", None) is not None:
                _sampling["temperature"] = model.temperature
            if getattr(model, "sampling", None):
                _sampling.update({k: v for k, v in model.sampling.items() if v is not None})
            results[model.name] = _test_model(model, provider, prompts, max_tokens, _sampling, timeout)
            _checkpoint()

        # Managed local models load one at a time. Consecutive models on the SAME port
        # (e.g. a thinking on/off pair sharing one server) reuse the running server
        # instead of stop/start between them — a real win for large models.
        last_port = None
        for model in local_models:
            _purge_and_report()   # reclaim swap between models (sudo -n; silent if not cached)
            provider = providers.get(model.provider)
            if not provider:
                print(f"  [skip] {model.name}: unknown provider '{model.provider}'")
                continue

            is_managed = model.port in managed_ports
            if is_managed and _base:
                if model.port == last_port:
                    print(f"  Reusing running server on :{model.port} for {model.name}")
                else:
                    _stop_all_managed(_base)
                    print(f"  Starting {model.name}...")
                    if not _start_server(_base, model):
                        print(f"  [skip] {model.name}: failed to start server")
                        last_port = None
                        continue
                    last_port = model.port
            elif model.type == "local":
                healthy = check_health(provider, model)
                if not healthy:
                    print(f"  [skip] {model.name}: server not responding")
                    continue

            _sampling = {"temperature": temperature}
            if getattr(model, "temperature", None) is not None:
                _sampling["temperature"] = model.temperature
            if getattr(model, "sampling", None):
                _sampling.update({k: v for k, v in model.sampling.items() if v is not None})
            results[model.name] = _test_model(model, provider, prompts, max_tokens, _sampling, timeout)
            _checkpoint()
    except KeyboardInterrupt:
        print("\n  [cancelled] saving partial results before exit…")
        _checkpoint(" (partial)")
        if managed_ports and _base:
            _stop_all_managed(_base)
        return results

    if managed_ports and _base:
        _stop_all_managed(_base)

    return results


def _test_model(
    model: ModelConfig,
    provider: ProviderConfig,
    prompts: List[Prompt],
    max_tokens: int,
    sampling: Dict,
    timeout: float,
) -> List[TestResult]:
    model_results = []
    print(f"\n  Testing: {model.name} ({model.description})")

    for prompt in prompts:
        print(f"    {prompt.name}...", end=" ", flush=True)
        result = run_test(model, provider, prompt, max_tokens, sampling, timeout=timeout)
        model_results.append(result)

        if result.response.error:
            print(f"ERROR: {result.response.error[:80]}")
        else:
            tok_note = f" (+{result.response.reasoning_tokens} thinking)" if result.response.reasoning_tokens else ""
            spec_note = ""
            if result.response.speculation_stats:
                acc = result.response.speculation_stats.get("acceptance_rate")
                if acc:
                    spec_note = f" | spec_acc: {acc:.2f}"
                elif "accepted_tokens" in result.response.speculation_stats:
                    spec_note = f" | spec_acc: {result.response.speculation_stats['accepted_tokens']}"

            # Elapsed time is already wall-clock time from call_model
            print(f"{result.score}/10  ({result.response.output_tokens} tok{tok_note}, wall: {result.response.elapsed:.2f}s, {result.response.tok_per_sec:.1f} tok/s{spec_note})")

    return model_results


def save_results(
    results: Dict[str, List[TestResult]],
    results_dir: str,
    run_name: Optional[str] = None,
):
    """Save raw results. If run_name given, (re)use that run dir — enables
    incremental saves during a multi-model run so a cancel keeps completed
    models. Otherwise create a fresh timestamped dir."""
    if run_name:
        run_dir = Path(results_dir) / run_name
    else:
        run_dir = Path(results_dir) / f"quality_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save raw JSON
    raw = {}
    for model_name, model_results in results.items():
        model_dir = run_dir / model_name
        model_dir.mkdir(exist_ok=True)
        raw[model_name] = []
        for r in model_results:
            entry = {
                "prompt": r.prompt_name,
                "score": r.score,
                "content": r.response.content,            # full text — caps hid final answers on long AIME/math responses
                "reasoning": r.response.reasoning_content,
                "elapsed": r.response.elapsed,
                "tok_per_sec": r.response.tok_per_sec,
                "output_tokens": r.response.output_tokens,
                "reasoning_tokens": r.response.reasoning_tokens,
                "error": r.response.error,
            }
            raw[model_name].append(entry)
            with open(model_dir / f"{r.prompt_name}.json", "w") as f:
                json.dump(entry, f, indent=2)

    return run_dir

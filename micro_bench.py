#!/usr/bin/env python3
"""Micro-benchmark for spec-decode tuning — start one mlx_vlm.server config, run a fixed
set of short prompts, report mean tok/s. Reusable across targets/drafters/draft-block-size.

Runs ONE server at a time (start → test → stop) so there's no GPU contention. Uses
temperature=0 (greedy) so spec-decode verify is exact-argmax-match and runs are comparable.

Usage:
  # plain-AR baseline (no drafter)
  python micro_bench.py --label "12B plain" --target mlx-community/gemma-4-12B-it-4bit \
      --kv-bits 3.5 --kv-quant-scheme turboquant --port 8161
  # MTP default
  python micro_bench.py --label "12B MTP" --target mlx-community/gemma-4-12B-it-4bit \
      --draft-model mlx-community/gemma-4-12B-it-assistant-4bit --draft-kind mtp \
      --kv-bits 3.5 --kv-quant-scheme turboquant --port 8162
  # MTP with a larger draft-block-size ceiling
  python micro_bench.py --label "12B MTP bs8" --target mlx-community/gemma-4-12B-it-4bit \
      --draft-model mlx-community/gemma-4-12B-it-assistant-4bit --draft-kind mtp \
      --draft-block-size 8 --kv-bits 3.5 --kv-quant-scheme turboquant --port 8163
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

# Fixed prompt set — short, bounded answers (~100-400 tok) so generation length is comparable
# across configs and each prompt runs in a few seconds. Mix of explain/code/summarize/reason.
PROMPTS = [
    ("explain", "Explain how a hash table works, including how collisions are handled. Keep it to about 200 words."),
    ("code", "Write a Python function that reverses a singly linked list. Include a one-line explanation."),
    ("summary", "Summarize the plot of Shakespeare's Hamlet in about 150 words."),
    ("reason", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Explain your reasoning briefly."),
    ("compare", "Compare TCP and UDP. Give three key differences, in about 150 words."),
]

# Long-generation set — spec-decode only pays off once generations are long enough for accepted
# tokens to compound past the draft overhead. These elicit ~1000-2000 tok answers.
LONG_PROMPTS = [
    ("tutorial", "Write a detailed, step-by-step tutorial on implementing a REST API in Python from scratch using only the standard library. Include complete code, routing, JSON handling, and error cases. Be thorough."),
    ("design", "Design a distributed rate limiter. Cover the algorithm choice, data storage, consistency tradeoffs, failure modes, and how it scales. Write at least 800 words with concrete examples."),
    ("story", "Write a 1000-word science fiction short story about an engineer who discovers their AI assistant has been quietly optimizing their life for years."),
]



def wait_health(port, pid, timeout=360):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pid.poll() is not None:
            return False  # server died
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def run_prompts(port, model_id, max_tokens, prompts):
    results = []
    for name, text in prompts:
        body = json.dumps({
            "model": model_id, "messages": [{"role": "user", "content": text}],
            "max_tokens": max_tokens, "temperature": 0,
        }).encode()
        t0 = time.time()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                resp = json.loads(r.read())
        except Exception as e:
            print(f"    {name}: ERROR {e}", file=sys.stderr)
            continue
        wall = time.time() - t0
        ct = resp.get("usage", {}).get("completion_tokens", 0)
        tps = ct / wall if wall > 0 else 0.0
        results.append((name, ct, wall, tps))
        print(f"    {name:8} {ct:4} tok  {wall:5.1f}s  {tps:5.1f} tok/s")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--target", required=True, help="target model HF id / path")
    ap.add_argument("--draft-model", default=None)
    ap.add_argument("--draft-kind", default="mtp", choices=["mtp", "dflash", "eagle3"])
    ap.add_argument("--draft-block-size", type=int, default=None)
    ap.add_argument("--kv-bits", default=None)
    ap.add_argument("--kv-quant-scheme", default=None)
    ap.add_argument("--prefill-step-size", type=int, default=None,
                    help="tokens per prefill step (mlx_vlm default 2048); larger = fewer prefill iterations")
    ap.add_argument("--python", default=os.path.expanduser("~/dev/eagle-venv/bin/python"))
    ap.add_argument("--backend", choices=["mlx_vlm", "dflash", "mtplx"], default="mlx_vlm",
                    help="server backend (dflash uses dflash_mlx.serve; mtplx uses the mtplx tool)")
    ap.add_argument("--draft-window-size", type=int, default=None,
                    help="[dflash] drafter context rolling-window tokens (bigger → better acceptance, more compute)")
    ap.add_argument("--draft-quant", default=None,
                    help="[dflash] drafter quantization spec (e.g. 4bit) → faster drafting")
    ap.add_argument("--depth", type=int, default=None,
                    help="[mtplx] native MTP depth (default 3); higher = more tokens speculated/round")
    ap.add_argument("--no-mtp", action="store_true",
                    help="[mtplx] disable MTP — plain-AR baseline within the mtplx server")
    ap.add_argument("--force", action="store_true",
                    help="[mtplx] add --unsafe-force-unverified --yes (3rd-party models fail mtplx's gate)")
    ap.add_argument("--port", type=int, default=8161)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--long", action="store_true",
                    help="use the long-generation prompt set (tests where spec-decode should shine)")
    args = ap.parse_args()
    prompts = LONG_PROMPTS if args.long else PROMPTS

    if args.backend == "dflash":
        # dflash_mlx.serve lives in the repo .venv; loads model+draft at startup (not lazy).
        dflash_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "bin", "python")
        cmd = [dflash_py, "-m", "dflash_mlx.serve", "--host", "127.0.0.1",
               "--port", str(args.port), "--model", args.target]
        if args.draft_model:
            cmd += ["--draft", args.draft_model]  # dflash uses --draft, not --draft-model
        if args.draft_window_size:
            cmd += ["--draft-window-size", str(args.draft_window_size)]
        if args.draft_quant:
            cmd += ["--draft-quant", args.draft_quant]
        if args.prefill_step_size:
            cmd += ["--prefill-step-size", str(args.prefill_step_size)]
    elif args.backend == "mtplx":
        # mtplx tool: native MTP on models that ship an MTP head. Loads from ~/.mtplx/models by repo id.
        cmd = ["/opt/homebrew/bin/mtplx", "quickstart", "--model", args.target,
               "--host", "127.0.0.1", "--port", str(args.port)]
        if args.force:
            cmd += ["--unsafe-force-unverified", "--yes"]  # 3rd-party models fail mtplx's verification gate
        if args.no_mtp:
            cmd += ["--no-mtp"]            # plain-AR baseline within mtplx
        elif args.depth:
            cmd += ["--depth", str(args.depth)]   # default is depth 3 if neither set
    else:
        cmd = [args.python, "-m", "mlx_vlm.server", "--host", "127.0.0.1",
               "--port", str(args.port), "--model", args.target]
        if args.draft_model:
            cmd += ["--draft-model", args.draft_model, "--draft-kind", args.draft_kind]
        if args.draft_block_size:
            cmd += ["--draft-block-size", str(args.draft_block_size)]
        if args.kv_bits:
            cmd += ["--kv-bits", args.kv_bits]
        if args.kv_quant_scheme:
            cmd += ["--kv-quant-scheme", args.kv_quant_scheme]
        if args.prefill_step_size:
            cmd += ["--prefill-step-size", str(args.prefill_step_size)]
    env = dict(os.environ, HF_HUB_OFFLINE="1")

    print(f"[{args.label}] starting server (port {args.port})...")
    log = open(f"/tmp/mb_{args.port}.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                            env=env, preexec_fn=os.setsid)
    try:
        if not wait_health(args.port, proc, 360):
            print(f"[{args.label}] SERVER FAILED TO START. Tail of log:", file=sys.stderr)
            sys.stderr.write(open(f"/tmp/mb_{args.port}.log").read()[-1500:])
            return 1
        print(f"[{args.label}] up — running {len(prompts)} prompts (temp 0, max {args.max_tokens} tok):")
        res = run_prompts(args.port, args.target, args.max_tokens, prompts)
        if res:
            mean_tps = sum(r[3] for r in res) / len(res)
            mean_wall = sum(r[2] for r in res) / len(res)
            tot_tok = sum(r[1] for r in res)
            print(f"[{args.label}] >>> MEAN {mean_tps:.1f} tok/s | wall/prompt {mean_wall:.1f}s | "
                  f"tokens {tot_tok} | n={len(res)}")
        else:
            print(f"[{args.label}] >>> no successful prompts")
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        time.sleep(3)  # let GPU memory free before next config
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""27B quant bake-off: 4 cached quants via a CONSTANT plain-MLX-AR runner
(serve-qwopus.py). Sequential loads (one resident at a time). Varies only the
quant -> isolates quant throughput. tok/s + wall + coherence sniff."""
import httpx, time, subprocess, os, statistics

BASE = "/Users/lenprokopets/dev/llm-benchmark"
VENV = f"{BASE}/.venv/bin/python3"
PORT = 8120

MODELS = [
    ("4bit",      "mlx-community/Qwen3.6-27B-4bit"),
    ("optiq",     "mlx-community/Qwen3.6-27B-OptiQ-4bit"),
    ("mxfp4",     "nightmedia/Qwen3.6-27B-Text-mxfp4-mlx"),
    ("nvfp4-mtp", "sakamakismile/Qwen3.6-27B-Text-NVFP4-MTP"),
]
PROMPTS = [
    ("code",   "Write a Python function that returns the nth Fibonacci number, with memoization and a docstring."),
    ("reason", "A train leaves Boston at 3pm going 60mph; another leaves NYC 215 miles away at 4pm going 80mph toward Boston. When do they meet? Reason briefly."),
    ("short",  "In one sentence, what is the difference between TCP and UDP?"),
]
MAXTOK = 220


def wait_health(port, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if httpx.get(f"http://localhost:{port}/health", timeout=3).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1.5)
    return False


def hit(port, prompt, maxtok):
    t0 = time.time()
    r = httpx.post(f"http://localhost:{port}/v1/chat/completions",
                   json={"model": "x", "messages": [{"role": "user", "content": prompt}],
                         "max_tokens": maxtok, "temperature": 0.0},
                   timeout=maxtok * 3 + 120)
    wall = time.time() - t0
    d = r.json()
    if "choices" not in d:
        return 0, wall, "ERROR: " + str(d)[:200]
    out = d.get("usage", {}).get("completion_tokens", 0)
    content = d["choices"][0]["message"].get("content", "") or ""
    return out, wall, content


def kill_port(port):
    subprocess.run(["bash", "-c", f"lsof -tiTCP:{port} -sTCP:LISTEN | xargs kill -9 2>/dev/null"])


def run_quant(name, repo):
    print(f"\n=== {name}: {repo} starting...", flush=True)
    log = f"{BASE}/logs/_bake_{name}.log"
    lf = open(log, "wb")
    cmd = [VENV, f"{BASE}/serve-qwopus.py", "--host", "0.0.0.0", "--port", str(PORT),
           "--model", repo, "--model-name", name]
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT,
                         env={**os.environ, "HF_HUB_OFFLINE": "1"})
    if not wait_health(PORT):
        print("  LOAD FAILED. log tail:")
        print(open(log).read()[-1500:])
        kill_port(PORT)
        return None
    print("  ready.", flush=True)
    hit(PORT, "hi", 8)  # warmup
    res = {}
    for pn, prompt in PROMPTS:
        out, wall, content = hit(PORT, prompt, MAXTOK)
        res[pn] = (out, wall, out / wall if wall > 0 else 0, content)
        print(f"  {pn:7s} out={out:4d} wall={wall:5.1f}s tps={out/wall:5.1f}", flush=True)
    p.terminate()
    kill_port(PORT)
    time.sleep(3)
    return res


allres = {name: run_quant(name, repo) for name, repo in MODELS}

print("\n\n=========== 27B QUANT BAKE-OFF (plain MLX AR) ===========")
print(f"{'quant':10s} | {'avg tps':>7s} | per-prompt tok/s (code/reason/short) | coherence")
for name, _ in MODELS:
    r = allres.get(name)
    if not r:
        print(f"{name:10s} |  FAILED TO LOAD")
        continue
    tps = [r[p][2] for p, _ in PROMPTS]
    avg = statistics.mean(tps)
    coh = all(len(r[p][3]) > 20 and not r[p][3].startswith("ERROR") for p, _ in PROMPTS)
    per = " / ".join(f"{r[p][2]:.1f}" for p, _ in PROMPTS)
    print(f"{name:10s} | {avg:7.1f} | {per:30s} | {'ok' if coh else 'CHECK OUTPUT'}")

print("\n--- sample output (code prompt, first 120 chars) ---")
for name, _ in MODELS:
    r = allres.get(name)
    if r and "code" in r:
        print(f"  {name:10s}: {r['code'][3][:120]!r}")

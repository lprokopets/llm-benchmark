#!/usr/bin/env python3
"""Mini Buzz Watcher for Hermes on Mac mini. Polls agent-lab via SSH tunnel."""
import json, os, re, sys, time, subprocess
from datetime import datetime, timezone

# ---- CONFIG ----
BUZZ_CLI = "buzz"  # must be on PATH
RELAY_URL = "http://localhost:3000"
CHANNEL = "74262c1e-61a3-49d4-b473-7e4cc862b8c4"
KEY_FILE = os.path.expanduser("~/.config/buzz-prototype/hermes-mac-mini.nsec")
STATE_FILE = os.path.expanduser("~/dev/buzz/logs/mini-watcher-state.json")
POLL = 20
MY_NAME = "hermes-mac-mini"

def key():
    with open(KEY_FILE) as f: return f.read().strip()

def buzz(*args, timeout=15):
    env = {**os.environ, "BUZZ_RELAY_URL": RELAY_URL, "BUZZ_PRIVATE_KEY": key()}
    r = subprocess.run([BUZZ_CLI] + list(args), capture_output=True, text=True, timeout=timeout, env=env)
    return json.loads(r.stdout) if r.stdout.strip() else None

def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f: return json.load(f)
    return {"seen": {}, "last": None}

def save_state(s):
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    with open(STATE_FILE + ".tmp", "w") as f: json.dump(s, f)
    os.replace(STATE_FILE + ".tmp", STATE_FILE)

def reply_to(event_id, text):
    buzz("messages", "send", "--channel", CHANNEL, "--content", text, "--reply-to", event_id)

def process(msg, state):
    eid = msg.get("id", "")
    if eid in state["seen"]: return
    content = msg.get("content", "")
    pubkey = msg.get("pubkey", "")

    # Detect @mentions or direct asks
    triggered = MY_NAME.lower() in content.lower() or "herman" in content.lower() or "mini" in content.lower()

    if not triggered: return

    print(f"[{datetime.now().isoformat()}] Triggered by {pubkey[:12]}...: {content[:80]}")
    state["seen"][eid] = datetime.now(timezone.utc).isoformat()
    save_state(state)

    # Handle simple commands
    lower = content.lower()
    if "health" in lower or "status" in lower:
        reply_to(eid, f"**{MY_NAME}** online. SSH tunnel to Studio active. Watching agent-lab every {POLL}s.")
    elif "ping" in lower or "echo" in lower:
        reply_to(eid, f"Pong from **{MY_NAME}**! {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}")
    elif "list" in lower and "channel" in lower:
        try:
            ch = buzz("channels", "list")
            reply_to(eid, f"Joined channels: {json.dumps(ch)}")
        except Exception as e:
            reply_to(eid, f"Error listing channels: {e}")
    elif "rescue" in lower or "restart" in lower and "hermes" in lower:
        reply_to(eid, "Rescue mode: SSH'ing into Studio to restart Hermes gateway...")
        try:
            r = subprocess.run(["ssh", "-i", os.path.expanduser("~/.ssh/hermes-mac-mini-rescue"),
                "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=10",
                "lenprokopets@Lens-Mac-Studio.local",
                "launchctl kickstart -k gui/$(id -u)/local.hermes-gateway"],
                capture_output=True, text=True, timeout=20)
            reply_to(eid, f"Rescue command sent. Output: {r.stdout[:300] or '(none)'}. Errors: {r.stderr[:200] or '(none)'}")
        except Exception as e:
            reply_to(eid, f"Rescue FAILED: {e}")
    else:
        reply_to(eid, f"I'm **{MY_NAME}**, the Mac mini watcher. Commands: `health`, `ping`, `list channels`, `rescue hermes`.")

def main():
    print(f"[{datetime.now().isoformat()}] Mini Buzz Watcher starting...")
    print(f"  Relay: {RELAY_URL}  Channel: {CHANNEL[:8]}...")
    state = load_state()
    while True:
        try:
            msgs = buzz("messages", "get", "--channel", CHANNEL, "--limit", "10")
            if msgs:
                for m in msgs:
                    process(m, state)
            state["last"] = datetime.now(timezone.utc).isoformat()
            save_state(state)
        except KeyboardInterrupt:
            print("Shutting down.")
            break
        except Exception as e:
            print(f"Poll error: {e}", file=sys.stderr)
        time.sleep(POLL)

if __name__ == "__main__":
    main()

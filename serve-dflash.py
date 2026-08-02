#!/usr/bin/env python3
"""
DFlash Speculative Decoding Server
Port: 8099 | OpenAI-compatible API
Uses dflash-mlx block-diffusion speculative decoding for faster generation.
"""

import argparse
import json
import re
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import mlx.core as mx

from dflash_mlx.generate import (
    SummaryEvent,
    TokenEvent,
    build_offline_runtime_context,
    decode_token,
    get_stop_token_ids,
    load_runtime_bundle,
)
from dflash_mlx.generate import stream_dflash_generate


TOOL_CALL_RE = re.compile(
    r'<function=([^>]+)>(.*?)</function>',
    re.DOTALL,
)
PARAM_RE = re.compile(
    r'<parameter=([^>]+)>(.*?)</parameter>',
    re.DOTALL,
)


def parse_tool_calls(text: str):
    calls = []
    for m in TOOL_CALL_RE.finditer(text):
        func_name = m.group(1).strip()
        params_raw = m.group(2)
        arguments = {}
        for p in PARAM_RE.finditer(params_raw):
            arguments[p.group(1).strip()] = p.group(2).strip()
        calls.append({
            "name": func_name,
 "arguments": arguments,
        })
    return calls


def strip_tool_calls(text: str) -> str:
    parts = []
    last = 0
    for m in re.finditer(r' plate\s*\n?', text):
        parts.append(text[last:m.start()])
        last = m.end()
        break
    for m in TOOL_CALL_RE.finditer(text):
        if m.start() < last:
            continue
        last = m.end() + len(" plat")
    parts.append(text[last:])
    return parts[0].strip() if parts else text.strip()


def tokenize_prompt(tokenizer, messages, tools=None):
    kwargs = {
        "tokenize": True,
        "add_generation_prompt": True,
        "enable_thinking": False,
    }
    if tools:
        kwargs["tools"] = tools
    if hasattr(tokenizer, "apply_chat_template"):
        prompt_tokens = tokenizer.apply_chat_template(
            messages, **kwargs
        )
        return list(prompt_tokens)
    else:
        prompt_text = "\n".join(
            f"{m['role']}: {m['content']}" for m in messages
        ) + "\nassistant: "
        return list(tokenizer.encode(prompt_text))


def make_tool_call_id():
    return f"call_{uuid.uuid4().hex[:24]}"


def build_tool_call_response(gen_id, created, model_name, prompt_toks, token_count, tool_calls, content_text):
    openai_tool_calls = []
    for i, tc in enumerate(tool_calls):
        openai_tool_calls.append({
            "id": make_tool_call_id(),
            "type": "function",
            "function": {
                "name": tc["name"],
                "arguments": json.dumps(tc["arguments"]),
            },
            "index": i,
        })
    return {
        "id": gen_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": content_text or None,
                "tool_calls": openai_tool_calls,
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {
            "prompt_tokens": prompt_toks,
            "completion_tokens": token_count,
            "total_tokens": prompt_toks + token_count,
        },
    }


def generate_completion(
    target_model,
    tokenizer,
    draft_model,
    target_ops=None,
    draft_backend=None,
    runtime_context=None,
    model_name: str = "",
    messages: List[Dict[str, str]] = None,
    max_tokens: int = 4096,
    temperature: float = 0.3,
    tools=None,
) -> Dict[str, Any]:
    prompt_tokens = tokenize_prompt(tokenizer, messages, tools=tools)
    gen_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    prompt_toks = len(prompt_tokens)

    stop_token_ids = get_stop_token_ids(tokenizer)

    start = time.time()

    generated_ids = []
    token_count = 0
    acceptance_ratio = 0.0

    for event in stream_dflash_generate(
        target_model=target_model,
        target_ops=target_ops,
        tokenizer=tokenizer,
        draft_model=draft_model,
        draft_backend=draft_backend,
        runtime_context=runtime_context,
        prompt="",
        max_new_tokens=max_tokens,
        use_chat_template=False,
        stop_token_ids=stop_token_ids,
        prompt_tokens_override=prompt_tokens,
    ):
        if isinstance(event, TokenEvent):
            generated_ids.append(int(event.token_id))
            token_count = int(event.generated_tokens)
        elif isinstance(event, SummaryEvent):
            token_count = int(event.generation_tokens)
            acceptance_ratio = float(event.acceptance_ratio or 0.0)

    full_text = "".join(
        decode_token(tokenizer, tid) for tid in generated_ids
    )

    elapsed = time.time() - start
    tps = token_count / elapsed if elapsed > 0 else 0.0

    print(f"[{gen_id}] {token_count} tok in {elapsed:.1f}s = {tps:.1f} tok/s (acceptance: {acceptance_ratio:.1%})")

    tool_calls = parse_tool_calls(full_text)
    if tool_calls:
        content_text = strip_tool_calls(full_text)
        print(f"  -> {len(tool_calls)} tool call(s): {[tc['name'] for tc in tool_calls]}")
        return build_tool_call_response(
            gen_id, created, model_name, prompt_toks, token_count,
            tool_calls, content_text,
        )

    return {
        "id": gen_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": full_text},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_toks,
            "completion_tokens": token_count,
            "total_tokens": prompt_toks + token_count,
        },
        "_timing": {
            "elapsed_s": round(elapsed, 2),
            "tok_per_sec": round(tps, 1),
            "acceptance_ratio": round(acceptance_ratio, 3),
        },
    }


def stream_completion(
    target_model, tokenizer, draft_model, target_ops=None,
    draft_backend=None, runtime_context=None, model_name: str = "",
    messages: List[Dict[str, str]] = None,
    max_tokens: int = 4096,
    temperature: float = 0.3, tools=None,
):
    prompt_tokens = tokenize_prompt(tokenizer, messages, tools=tools)
    gen_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    prompt_toks = len(prompt_tokens)

    stop_token_ids = get_stop_token_ids(tokenizer)

    start = time.time()
    generated_text = []
    token_count = 0
    final_acceptance = 0.0

    for event in stream_dflash_generate(
        target_model=target_model,
        target_ops=target_ops,
        tokenizer=tokenizer,
        draft_model=draft_model,
        draft_backend=draft_backend,
        runtime_context=runtime_context,
        prompt="",
        max_new_tokens=max_tokens,
        use_chat_template=False,
        stop_token_ids=stop_token_ids,
        prompt_tokens_override=prompt_tokens,
    ):
        if isinstance(event, TokenEvent):
            token_id = int(event.token_id)
            if token_id in stop_token_ids:
                continue
            token_count = int(event.generated_tokens)
            text = decode_token(tokenizer, token_id)
            generated_text.append(text)

            chunk = {
                "id": gen_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": {"content": text},
                    "finish_reason": None,
                }],
            }
            yield f"data: {json.dumps(chunk)}\n\n"

        elif isinstance(event, SummaryEvent):
            token_count = int(event.generation_tokens)
            final_acceptance = float(event.acceptance_ratio or 0.0)

    full_text = "".join(generated_text)
    tool_calls = parse_tool_calls(full_text)

    if tool_calls:
        content_text = strip_tool_calls(full_text)
        print(f"[{gen_id}] {token_count} tok in {time.time()-start:.1f}s (acceptance: {final_acceptance:.1%}) -> {len(tool_calls)} tool call(s): {[tc['name'] for tc in tool_calls]}")
        openai_tool_calls = []
        for i, tc in enumerate(tool_calls):
            openai_tool_calls.append({
                "id": make_tool_call_id(),
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": json.dumps(tc["arguments"]),
                },
                "index": i,
            })
        tc_chunk = {
            "id": gen_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": openai_tool_calls,
                },
                "finish_reason": "tool_calls",
            }],
        }
        yield f"data: {json.dumps(tc_chunk)}\n\n"
        yield "data: [DONE]\n\n"
    else:
        print(f"[{gen_id}] {token_count} tok in {time.time()-start:.1f}s (acceptance: {final_acceptance:.1%})")
        final_chunk = {
            "id": gen_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": token_count,
                "total_tokens": prompt_toks + token_count,
            },
        }
        yield f"data: {json.dumps(final_chunk)}\n\n"
        yield "data: [DONE]\n\n"


class DFlashHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    target_model = None
    tokenizer = None
    draft_model = None
    target_ops = None
    draft_backend = None
    runtime_context = None
    model_name = "dflash"

    def log_message(self, format, *args):
        pass

    def send_json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_error_json(self, message, status=400):
        self.send_json({"error": {"message": message, "type": "invalid_request_error"}}, status)

    def do_GET(self):
        if self.path == "/health":
            self.send_json({"status": "ok", "model": self.model_name})
        elif self.path == "/v1/models":
            self.send_json({
                "object": "list",
                "data": [{"id": self.model_name, "object": "model", "owned_by": "local"}],
            })
        else:
            self.send_error_json("Not found", 404)

    def do_POST(self):
        if self.path == "/v1/chat/completions":
            self._handle_chat_completions()
        else:
            self.send_error_json("Not found", 404)

    def _handle_chat_completions(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, ValueError) as e:
            self.send_error_json(f"Invalid JSON: {e}")
            return

        messages = body.get("messages")
        if not messages:
            self.send_error_json("messages is required")
            return

        is_stream = body.get("stream", False)
        max_tokens = body.get("max_tokens", 4096)
        temperature = body.get("temperature", 0.3)
        tools = body.get("tools")

        print(f"[request] stream={is_stream} max_tokens={max_tokens} msgs={len(messages)} tools={len(tools) if tools else 0}")

        try:
            if is_stream:
                self._handle_stream(messages, max_tokens, temperature, tools)
            else:
                self._handle_non_stream(messages, max_tokens, temperature, tools)

        except (BrokenPipeError, ConnectionResetError):
            print("WARNING: Client disconnected during generation")
        except Exception as e:
            print(f"ERROR: {e}")
            import traceback
            traceback.print_exc()
            try:
                self.send_error_json(f"Generation failed: {e}", 500)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _handle_non_stream(self, messages, max_tokens, temperature, tools):
        result = generate_completion(
            target_model=self.target_model,
            tokenizer=self.tokenizer,
            draft_model=self.draft_model,
            target_ops=self.target_ops,
            draft_backend=self.draft_backend,
            runtime_context=self.runtime_context,
            model_name=self.model_name,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
        )
        timing = result.pop("_timing", None)
        if timing:
            print(f"  -> {timing['tok_per_sec']} tok/s | acceptance: {timing['acceptance_ratio']:.1%}")
        self.send_json(result)

    def _handle_stream(self, messages, max_tokens, temperature, tools):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        for sse_line in stream_completion(
            target_model=self.target_model,
            tokenizer=self.tokenizer,
            draft_model=self.draft_model,
            target_ops=self.target_ops,
            draft_backend=self.draft_backend,
            runtime_context=self.runtime_context,
            model_name=self.model_name,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
        ):
            self.wfile.write(sse_line.encode())
            self.wfile.flush()


def main():
    parser = argparse.ArgumentParser(description="DFlash Speculative Decoding Server")
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--model", default=None, help="Target model path or HF ref")
    parser.add_argument("--draft", default=None, help="Draft model path or HF ref (auto-resolved if omitted)")
    parser.add_argument("--model-name", default=None, help="Model name for API responses")
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    model_ref = args.model or "mlx-community/Qwen3.6-35B-A3B-4bit"
    draft_ref = args.draft
    model_name = args.model_name or Path(model_ref).name

    if mx.metal.is_available():
        wired_limit = mx.device_info()["max_recommended_working_set_size"]
        mx.set_cache_limit(wired_limit // 2)

    print(f"Loading target model: {model_ref}")
    if draft_ref:
        print(f"Draft model: {draft_ref}")

    bundle = load_runtime_bundle(
        model_ref=model_ref,
        draft_ref=draft_ref,
    )
    print(f"Models loaded. Draft: {bundle.resolved_draft_ref}")

    target_model = bundle.target_model
    tokenizer = bundle.tokenizer
    draft_model = bundle.draft_model
    print()

    DFlashHandler.target_model = target_model
    DFlashHandler.tokenizer = tokenizer
    DFlashHandler.draft_model = draft_model
    DFlashHandler.target_ops = bundle.target_ops
    DFlashHandler.draft_backend = bundle.draft_backend
    DFlashHandler.runtime_context = build_offline_runtime_context()
    DFlashHandler.model_name = model_name

    server = HTTPServer((args.host, args.port), DFlashHandler)
    print(f"DFlash server: http://localhost:{args.port}/v1/chat/completions")
    print(f"Health check:  http://localhost:{args.port}/health")
    print()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()

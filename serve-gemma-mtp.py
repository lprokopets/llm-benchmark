#!/usr/bin/env python3
"""
Gemma 4 MTP Speculative Decoding Server
Uses Google's native Multi-Token Prediction for Gemma 4 26B A4B.
Port: 8116 | OpenAI-compatible API
"""

import argparse
import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List

import mlx.core as mx
from mlx_vlm import load as vlm_load
from mlx_vlm.generate import stream_generate
from mlx_vlm.speculative.drafters import resolve_drafter_kind
from mlx_vlm.utils import load_config, get_model_and_args, update_module_configs
from mlx.utils import tree_flatten


def load_drafter_relaxed(path_or_repo, kind=None):
    """Load MTP drafter with proper quantization handling."""
    from mlx_vlm.utils import get_model_path, load_config, get_model_and_args, update_module_configs
    import glob
    import mlx.nn as nn

    path = get_model_path(path_or_repo)
    resolved = resolve_drafter_kind(path, kind)

    config = load_config(path)

    # Ensure quantization is properly configured for 4-bit affine
    if "quantization" not in config and "quantization_config" in config:
        config["quantization"] = {
            "group_size": config["quantization_config"].get("group_size", 64),
            "bits": 4,
            "mode": "affine",
        }

    model_class, _ = get_model_and_args(config=config)
    config.setdefault("text_config", config.pop("llm_config", {}))
    config.setdefault("vision_config", {})
    config.setdefault("audio_config", {})
    model_config = model_class.ModelConfig.from_dict(config)
    model_config = update_module_configs(model_config, model_class, config, ["text", "vision", "perceiver", "projector", "audio"])
    draft = model_class.Model(model_config)

    # Apply quantization before loading weights
    quantization = config.get("quantization")
    if quantization is not None:
        weight_files = [wf for wf in glob.glob(str(path / "*.safetensors"))
                        if not wf.endswith("consolidated.safetensors")]
        all_weights = {}
        for wf in weight_files:
            all_weights.update(mx.load(wf))

        def get_class_predicate(p, m):
            if not hasattr(m, "to_quantized"):
                return False
            if hasattr(m, "weight") and m.weight.size % 64 != 0:
                return False
            return f"{p}.scales" in all_weights

        nn.quantize(
            draft,
            group_size=quantization["group_size"],
            bits=quantization["bits"],
            mode=quantization.get("mode", "affine"),
            class_predicate=get_class_predicate,
        )

        draft.load_weights(list(all_weights.items()), strict=False)
    else:
        weight_files = [wf for wf in glob.glob(str(path / "*.safetensors"))
                        if not wf.endswith("consolidated.safetensors")]
        all_weights = {}
        for wf in weight_files:
            all_weights.update(mx.load(wf))
        draft.load_weights(list(all_weights.items()), strict=False)

    mx.eval(draft.parameters())
    draft.eval()
    return draft, resolved


def generate_completion(
    model, processor, draft_model, model_name: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 4096, temperature: float = 0.3,
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )

    gen_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    # Count prompt tokens
    prompt_toks = len(tokenizer.encode(prompt_text))

    start = time.time()
    generated_text = ""
    token_count = 0
    gen_tps = 0.0
    acceptance_rate = 0.0

    for result in stream_generate(
        model=model,
        processor=processor,
        prompt=prompt_text,
        draft_model=draft_model,
        draft_kind="mtp",
        max_tokens=max_tokens,
        temperature=temperature,
    ):
        generated_text += result.text
        token_count = result.generation_tokens
        gen_tps = result.generation_tps

    # Get acceptance rate from drafter
    if hasattr(draft_model, "accept_lens") and draft_model.accept_lens:
        avg_accept = sum(draft_model.accept_lens) / len(draft_model.accept_lens)
        block_size = getattr(draft_model.config, "block_size", 4)
        acceptance_rate = avg_accept / block_size

    elapsed = time.time() - start
    tps = token_count / elapsed if elapsed > 0 else gen_tps

    print(f"[{gen_id}] {token_count} tok in {elapsed:.1f}s = {tps:.1f} tok/s "
          f"(acceptance: {acceptance_rate:.1%}, avg block: {avg_accept:.1f}/{block_size})")

    return {
        "id": gen_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": generated_text},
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
            "acceptance_rate": round(acceptance_rate, 3),
        },
    }


class MTPHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    model = None
    processor = None
    draft_model = None
    model_name = "gemma4-mtp"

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
        enable_thinking = body.get(
            "enable_thinking",
            body.get("chat_template_kwargs", {}).get("enable_thinking", False),
        )

        print(f"[request] stream={is_stream} max_tokens={max_tokens} msgs={len(messages)}")

        try:
            if is_stream:
                self._handle_stream(messages, max_tokens, temperature, enable_thinking)
            else:
                self._handle_non_stream(messages, max_tokens, temperature, enable_thinking)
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

    def _handle_non_stream(self, messages, max_tokens, temperature, enable_thinking=False):
        result = generate_completion(
            model=self.model, processor=self.processor,
            draft_model=self.draft_model, model_name=self.model_name,
            messages=messages, max_tokens=max_tokens,
            temperature=temperature, enable_thinking=enable_thinking,
        )
        timing = result.pop("_timing", None)
        if timing:
            print(f"  -> {timing['tok_per_sec']} tok/s | acceptance: {timing['acceptance_rate']:.1%}")
        self.send_json(result)

    def _handle_stream(self, messages, max_tokens, temperature, enable_thinking=False):
        tokenizer = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        gen_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        prompt_toks = len(tokenizer.encode(prompt_text))

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        start = time.time()
        token_count = 0

        for result in stream_generate(
            model=self.model,
            processor=self.processor,
            prompt=prompt_text,
            draft_model=self.draft_model,
            draft_kind="mtp",
            max_tokens=max_tokens,
            temperature=temperature,
        ):
            if result.text:
                token_count = result.generation_tokens
                chunk = {
                    "id": gen_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": self.model_name,
                    "choices": [{
                        "index": 0,
                        "delta": {"content": result.text},
                        "finish_reason": None,
                    }],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()

        elapsed = time.time() - start
        tps = token_count / elapsed if elapsed > 0 else 0

        if hasattr(self.draft_model, "accept_lens") and self.draft_model.accept_lens:
            avg_accept = sum(self.draft_model.accept_lens) / len(self.draft_model.accept_lens)
            block_size = getattr(self.draft_model.config, "block_size", 4)
            print(f"[{gen_id}] {token_count} tok in {elapsed:.1f}s = {tps:.1f} tok/s "
                  f"(acceptance: {avg_accept/block_size:.1%})")
        else:
            print(f"[{gen_id}] {token_count} tok in {elapsed:.1f}s = {tps:.1f} tok/s")

        final_chunk = {
            "id": gen_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": self.model_name,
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
        self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def main():
    parser = argparse.ArgumentParser(description="Gemma 4 MTP Speculative Decoding Server")
    parser.add_argument("--port", type=int, default=8116)
    parser.add_argument("--model", default="models/majentik/gemma-4-26B-A4B-it-TurboQuant-MLX-4bit")
    parser.add_argument("--draft", default="models/inferencerlabs/gemma-4-26B-A4B-MTP-MLX-4.5bit")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    model_name = args.model_name or "gemma4-26b-mtp"

    if mx.metal.is_available():
        wired_limit = mx.device_info()["max_recommended_working_set_size"]
        mx.set_cache_limit(wired_limit // 2)

    print(f"Loading target model: {args.model}")
    model, processor = vlm_load(args.model)
    print("Target model loaded.")

    print(f"Loading MTP drafter: {args.draft}")
    draft_model, draft_kind = load_drafter_relaxed(args.draft, kind="mtp")
    print(f"MTP drafter loaded (kind={draft_kind}).")
    print()

    MTPHandler.model = model
    MTPHandler.processor = processor
    MTPHandler.draft_model = draft_model
    MTPHandler.model_name = model_name

    server = HTTPServer((args.host, args.port), MTPHandler)
    print(f"MTP server: http://localhost:{args.port}/v1/chat/completions")
    print(f"Health check:  http://localhost:{args.port}/health")
    print()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()

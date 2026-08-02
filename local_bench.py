import time
import argparse
from mlx_lm import load, generate
from mlx_lm.models import cache

# Custom cache class to fix signature issues with hybrid Qwen models
class TrimmableKVCache(cache.KVCache):
    def make_mask(self, N, offset=None, return_array=False, window_size=None):
        # Qwen hybrid models (3.5/3.6) and some small Qwen3 models expect an actual array
        # to perform mx.where(mask[..., None], ...). The "causal" string return type
        # from mlx_lm causes a TypeError. We force return_array=True.
        return cache.create_attention_mask(N, self.offset, True, window_size)

    def __getitem__(self, idx):
        # Qwen models sometimes expect cache[0] to return keys/values
        if idx == 0: return self.keys
        if idx == 1: return self.values
        raise IndexError

def benchmark_local(model_path, draft_model_path=None, prompt="Write a detailed technical explanation of how speculative decoding works in LLMs."):
    print(f"\n--- Benchmarking ---")
    print(f"Base Model:  {model_path}")
    print(f"Draft Model: {draft_model_path if draft_model_path else 'None (Baseline)'}")

    # Load model
    print("Loading model(s)...")
    # Using lazy=False to ensure everything is ready
    model, tokenizer = load(model_path)

    draft_model = None
    if draft_model_path:
        print(f"Loading draft model: {draft_model_path}")
        draft_model, _ = load(draft_model_path)

    # Workaround for trimmable cache in newer mlx-lm with hybrid models (Qwen 3.5/3.6)
    prompt_cache = None
    if draft_model:
        print("Initializing compatible trimmable caches for Qwen...")

        def make_trimmable_cache(m):
            # 1. Get the structurally correct cache for the model
            c = cache.make_prompt_cache(m)

            def convert(obj):
                if isinstance(obj, list): return [convert(i) for i in obj]
                if isinstance(obj, cache.CacheList):
                    obj.caches = [convert(c) for c in obj.caches]
                    return obj

                # If it's already trimmable, keep it! (e.g., ConcatenateKVCache in Qwen hybrid)
                if hasattr(obj, "is_trimmable") and obj.is_trimmable():
                    # But if it's the standard KVCache, it might need our signature fix
                    if type(obj) is cache.KVCache:
                        new_obj = TrimmableKVCache()
                        new_obj.keys, new_obj.values, new_obj.offset = obj.keys, obj.values, obj.offset
                        return new_obj
                    return obj

                # Replace non-trimmable (like ArraysCache) with our fixed KVCache
                return TrimmableKVCache()
            return convert(c)

        prompt_cache = make_trimmable_cache(model) + make_trimmable_cache(draft_model)

    # Warmup
    print("Warming up...")
    generate(model, tokenizer, prompt="Hi", max_tokens=10, draft_model=draft_model, prompt_cache=prompt_cache)

    # Real test
    print(f"Generating with prompt length: {len(prompt)} chars")

    start_wall = time.time()

    # Optimized for speed on M1/M2 Ultra (16-bit KV cache)
    output = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=256,
        draft_model=draft_model,
        prompt_cache=prompt_cache,
        verbose=True
    )

    end_wall = time.time()
    wall_time = end_wall - start_wall
    tokens = len(tokenizer.encode(output))

    print("\n--- Results ---")
    print(f"Tokens generated: {tokens}")
    print(f"Wall clock time:  {wall_time:.2f}s")
    print(f"Approx tok/s:     {tokens/wall_time:.2f}")

    if draft_model:
         print("\nCheck terminal output above for '[Speculative] Accepted: X' logs.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="mlx-community/Qwen3.6-35B-A3B-4bit")
    parser.add_argument("--draft", type=str, default=None)
    args = parser.parse_args()

    benchmark_local(args.model, args.draft)

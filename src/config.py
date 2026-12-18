"""Models and decoding settings. Change these here, not in the scripts.

`revision` is None until a model's first full run: generate.py then pins the
current commit and logs it. After that, write the logged commit here so
every later run uses exactly the same weights.
"""

MODELS = {
    # Candidates; final list still to be decided (see docs/PLAN.md, "Open decisions").
    "qwen": {"id": "Qwen/Qwen2.5-1.5B-Instruct", "revision": None},
    "gemma": {"id": "google/gemma-2-2b-it", "revision": None},  # gated
    "llama": {"id": "meta-llama/Llama-3.2-3B-Instruct", "revision": None},  # gated
    "phi": {"id": "microsoft/Phi-3.5-mini-instruct", "revision": None},
}

DECODING = {
    "max_new_tokens": 512,  # long enough that refusals and hedges aren't cut off
    "temperature": 0.7,
    "top_p": 1.0,  # no nucleus truncation; temperature alone controls randomness
    "sampled_runs": 3,
    "batch_size": 16,
    "base_seed": 20261219,
}

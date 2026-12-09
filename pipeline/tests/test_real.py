"""
Ground-truth check against the REAL Qwen3 weights.  Only runs in CI
(QWEN_REAL=1) because it downloads the checkpoints.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import qwen3_ref as R  # noqa: E402

pytestmark = pytest.mark.skipif(os.environ.get("QWEN_REAL") != "1", reason="set QWEN_REAL=1 (CI only)")

MODELS = os.environ.get("QWEN_MODELS", "Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B").split()
PROMPTS = ["The capital of France is", "床前明月光，疑是地上"]


@pytest.mark.parametrize("repo", MODELS)
def test_real_model_matches_hf(repo):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    d = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "*.txt"])
    tok = AutoTokenizer.from_pretrained(d)
    hf = Qwen3ForCausalLM.from_pretrained(d, torch_dtype=torch.float32, attn_implementation="eager").eval()
    import json

    cfg = R.Qwen3Cfg.from_dict(json.load(open(os.path.join(d, "config.json"))))
    W = R.SafetensorsWeights(d)
    for prompt in PROMPTS:
        ids = torch.tensor(tok(prompt)["input_ids"])
        with torch.no_grad():
            ref_logits = hf(ids[None]).logits[0]
            ref_gen = hf.generate(ids[None], max_new_tokens=4, do_sample=False)[0, len(ids):].tolist()
        out = R.forward(cfg, W, ids, want_logits="all")
        diff = float((out["logits"] - ref_logits).abs().max())
        print(f"{repo} | {prompt!r} | max|Δlogit| = {diff:.2e}")
        assert diff < 1e-3, diff
        assert torch.equal(out["logits"].argmax(-1), ref_logits.argmax(-1))
        assert R.greedy_generate(cfg, W, ids, 4) == ref_gen
    del hf

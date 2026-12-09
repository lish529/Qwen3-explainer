"""
Local correctness tests: no download needed.  A tiny randomly-initialised
Qwen3ForCausalLM (official HF implementation) is used as ground truth and
our hand-written forward pass must match it tensor by tensor.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import qwen3_ref as R  # noqa: E402

from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402


def make_tiny(tie=True, seed=0):
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,  # nH*hd = 128 != hidden 64, exactly like the real models
        intermediate_size=96,
        vocab_size=500,
        rope_theta=1_000_000.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=tie,
        max_position_embeddings=256,
        attn_implementation="eager",
    )
    model = Qwen3ForCausalLM(cfg).eval().float()
    # random (non-identity) norm weights so norms are really exercised
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "norm" in n:
                p.copy_(1.0 + 0.3 * torch.randn_like(p))
    return cfg, model


@pytest.fixture(scope="module", params=[True, False], ids=["tied", "untied"])
def tiny(request):
    cfg, model = make_tiny(tie=request.param)
    rcfg = R.Qwen3Cfg.from_dict(cfg.to_dict())
    W = R.DictWeights(dict(model.state_dict()))
    return cfg, model, rcfg, W


def run_ref(rcfg, W, ids):
    rec = {}

    def cb(L, name, t):
        rec[(L, name)] = t.clone()

    out = R.forward(rcfg, W, ids, rec=cb, want_logits="all")
    return out, rec


def test_logits_match(tiny):
    cfg, model, rcfg, W = tiny
    ids = torch.randint(0, cfg.vocab_size, (11,))
    with torch.no_grad():
        hf = model(ids[None]).logits[0]
    out, _ = run_ref(rcfg, W, ids)
    assert torch.allclose(out["logits"], hf, atol=1e-4, rtol=1e-4), (out["logits"] - hf).abs().max()


def test_layer_outputs_and_attention(tiny):
    cfg, model, rcfg, W = tiny
    ids = torch.randint(0, cfg.vocab_size, (9,))
    layer_out, qn, kn = {}, {}, {}
    hooks = []
    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(
            lambda m, a, o, i=i: layer_out.__setitem__(i, (o[0] if isinstance(o, tuple) else o)[0].detach())))
        hooks.append(layer.self_attn.q_norm.register_forward_hook(
            lambda m, a, o, i=i: qn.__setitem__(i, o[0].detach())))
        hooks.append(layer.self_attn.k_norm.register_forward_hook(
            lambda m, a, o, i=i: kn.__setitem__(i, o[0].detach())))
    with torch.no_grad():
        hf = model(ids[None], output_attentions=True)
    for h in hooks:
        h.remove()
    out, rec = run_ref(rcfg, W, ids)
    for L in range(cfg.num_hidden_layers):
        assert torch.allclose(rec[(L, "resid_out")], layer_out[L], atol=1e-4), L
        assert torch.allclose(rec[(L, "q_normed")], qn[L], atol=1e-4), L
        assert torch.allclose(rec[(L, "k_normed")], kn[L], atol=1e-4), L
        assert torch.allclose(rec[(L, "probs")], hf.attentions[L][0], atol=1e-5), L
        # every row of the causal attention sums to one and the future is masked
        p = rec[(L, "probs")]
        assert torch.allclose(p.sum(-1), torch.ones_like(p.sum(-1)), atol=1e-5)
        assert float(p.triu(1).abs().max()) == 0.0
        # residual bookkeeping
        assert torch.allclose(rec[(L, "resid_mid")] + rec[(L, "down")], rec[(L, "resid_out")], atol=1e-5)


def test_rope_matches_hf():
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding, apply_rotary_pos_emb

    cfg, _ = make_tiny()
    hd = cfg.head_dim
    T = 7
    rot = Qwen3RotaryEmbedding(cfg)
    x = torch.randn(1, 4, T, hd)
    pos = torch.arange(T)[None]
    cos, sin = rot(x, pos)
    qh, kh = apply_rotary_pos_emb(x, x, cos, sin)
    c2, s2 = R.rope_cos_sin(torch.arange(T), hd, cfg.rope_theta)
    ours = R.apply_rope(x[0].transpose(0, 1), c2, s2).transpose(0, 1)
    assert torch.allclose(ours, qh[0], atol=1e-5)


def test_rope_relative_property():
    """q(m)·k(n) after RoPE depends only on m-n."""
    hd = 32
    q, k = torch.randn(hd), torch.randn(hd)
    pos = torch.arange(20)
    cos, sin = R.rope_cos_sin(pos, hd, 1e6)
    Q = R.apply_rope(q.expand(20, 1, hd), cos, sin)[:, 0]
    K = R.apply_rope(k.expand(20, 1, hd), cos, sin)[:, 0]
    assert torch.allclose(Q[5] @ K[2], Q[15] @ K[12], atol=1e-4)
    assert torch.allclose(Q[9] @ K[9], q @ k, atol=1e-4)


def test_rmsnorm_matches_hf():
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    n = Qwen3RMSNorm(64, eps=1e-6)
    with torch.no_grad():
        n.weight.copy_(torch.randn(64))
    x = torch.randn(5, 64) * 3
    assert torch.allclose(n(x), R.rms_norm(x, n.weight, 1e-6), atol=1e-5)


def test_gqa_mapping_matches_repeat_kv():
    from transformers.models.qwen3.modeling_qwen3 import repeat_kv

    k = torch.randn(1, 2, 6, 8)  # (B, nKV, T, hd)
    hf = repeat_kv(k, 2)[0]  # (nH, T, hd)
    ours = k[0].transpose(0, 1).repeat_interleave(2, dim=1).transpose(0, 1)
    assert torch.equal(hf, ours)
    for h in range(4):
        assert torch.equal(hf[h], k[0, h // 2])


def test_greedy_matches_generate(tiny):
    cfg, model, rcfg, W = tiny
    ids = torch.randint(0, cfg.vocab_size, (5,))
    with torch.no_grad():
        g = model.generate(ids[None], max_new_tokens=6, do_sample=False, pad_token_id=0,
                           eos_token_id=None)[0, 5:].tolist()
    ours = R.greedy_generate(rcfg, W, ids, 6)
    assert ours == g


def test_param_breakdown_real_configs():
    c06 = R.Qwen3Cfg(1024, 28, 16, 8, 128, 3072, 151936)
    c17 = R.Qwen3Cfg(2048, 28, 16, 8, 128, 6144, 151936)
    b06, b17 = R.param_breakdown(c06), R.param_breakdown(c17)
    # Qwen3 tech report: 0.6B total / 0.44B non-embedding, 1.7B total / 1.4B non-embedding
    assert 0.59e9 < b06["total"] < 0.61e9 and 0.43e9 < b06["non_embedding"] < 0.45e9
    assert 1.70e9 < b17["total"] < 1.74e9 and 1.39e9 < b17["non_embedding"] < 1.42e9
    assert b06["kv_cache_bytes_per_token_bf16"] == 28 * 2 * 8 * 128 * 2


def test_param_breakdown_matches_tiny_model():
    cfg, model = make_tiny(tie=True)
    b = R.param_breakdown(R.Qwen3Cfg.from_dict(cfg.to_dict()))
    n = sum(p.numel() for p in model.parameters())  # tied params counted once
    assert b["total"] == n

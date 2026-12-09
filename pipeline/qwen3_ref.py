"""
A transparent, hand-written reference forward pass for Qwen3 dense models
(Qwen3-0.6B / 1.7B / ...).  Every intermediate tensor that the website
visualises is computed explicitly here and handed to a recorder callback,
so the numbers shown on the site are exactly the numbers of this function.

Correctness is enforced by tests that compare against the official
HuggingFace `Qwen3ForCausalLM` implementation (tests/test_tiny.py locally
with a random tiny model, tests/test_real.py in CI with the real weights).

All math is done in float32.  Weights may be stored in bf16 and are cast to
fp32 lazily, one matrix at a time, to keep peak memory low.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Callable, Dict, Optional

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
@dataclass
class Qwen3Cfg:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "Qwen3Cfg":
        head_dim = d.get("head_dim") or d["hidden_size"] // d["num_attention_heads"]
        return cls(
            hidden_size=d["hidden_size"],
            num_hidden_layers=d["num_hidden_layers"],
            num_attention_heads=d["num_attention_heads"],
            num_key_value_heads=d["num_key_value_heads"],
            head_dim=head_dim,
            intermediate_size=d["intermediate_size"],
            vocab_size=d["vocab_size"],
            rope_theta=float(d.get("rope_theta", 1_000_000.0)),
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-6)),
            tie_word_embeddings=bool(d.get("tie_word_embeddings", True)),
        )

    def to_dict(self) -> dict:
        return dict(self.__dict__)


# --------------------------------------------------------------------------
# Weight providers
# --------------------------------------------------------------------------
class Weights:
    """Lazy weight access by HF parameter name, always returning fp32."""

    def raw(self, name: str) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def has(self, name: str) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def get(self, name: str) -> torch.Tensor:
        return self.raw(name).to(torch.float32)

    def lm_head_name(self) -> str:
        return "lm_head.weight" if self.has("lm_head.weight") else "model.embed_tokens.weight"


class DictWeights(Weights):
    def __init__(self, sd: Dict[str, torch.Tensor]):
        self.sd = sd

    def raw(self, name):
        return self.sd[name].detach()

    def has(self, name):
        return name in self.sd


class SafetensorsWeights(Weights):
    """Reads weights lazily from a (possibly sharded) safetensors checkpoint dir."""

    def __init__(self, model_dir: str):
        from safetensors import safe_open

        self.model_dir = model_dir
        idx = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx):
            with open(idx) as f:
                wm = json.load(f)["weight_map"]
            files = sorted(set(wm.values()))
        else:
            files = ["model.safetensors"]
            wm = None
        self.handles = {fn: safe_open(os.path.join(model_dir, fn), framework="pt") for fn in files}
        if wm is None:
            wm = {k: files[0] for k in self.handles[files[0]].keys()}
        self.wm = wm
        self._cache: Dict[str, torch.Tensor] = {}

    def raw(self, name):
        if name not in self._cache:
            self._cache[name] = self.handles[self.wm[name]].get_tensor(name)
        return self._cache[name]

    def has(self, name):
        return name in self.wm

    def drop_cache(self):
        self._cache.clear()


# --------------------------------------------------------------------------
# Primitive ops (identical semantics to HF Qwen3)
# --------------------------------------------------------------------------
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.pow(2).mean(-1, keepdim=True)
    return w * (x * torch.rsqrt(var + eps))


def rope_inv_freq(head_dim: int, theta: float) -> torch.Tensor:
    return 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim))


def rope_cos_sin(pos: torch.Tensor, head_dim: int, theta: float):
    inv = rope_inv_freq(head_dim, theta)  # (hd/2,)
    freqs = pos.float()[:, None] * inv[None, :]  # (T, hd/2)
    emb = torch.cat([freqs, freqs], dim=-1)  # (T, hd)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (T, H, hd); cos/sin: (T, hd)"""
    return x * cos[:, None, :] + rotate_half(x) * sin[:, None, :]


def chunked_logits(h: torch.Tensor, W: Weights, name: str, chunk: int = 16384) -> torch.Tensor:
    """h: (N, d) fp32 -> (N, V) fp32, converting the (V, d) matrix in chunks."""
    raw = W.raw(name)
    outs = []
    for s in range(0, raw.shape[0], chunk):
        outs.append(h @ raw[s : s + chunk].to(torch.float32).T)
    return torch.cat(outs, dim=-1)


Recorder = Callable[[int, str, torch.Tensor], None]


def _noop(layer: int, name: str, t: torch.Tensor):
    return None


# --------------------------------------------------------------------------
# Forward
# --------------------------------------------------------------------------
@torch.no_grad()
def forward(
    cfg: Qwen3Cfg,
    W: Weights,
    ids: torch.Tensor,
    rec: Recorder = _noop,
    want_logits: str = "last",  # "last" | "all" | "none"
    free_layer: Optional[Callable[[int], None]] = None,
):
    """
    ids: (T,) int64 token ids.
    rec(layer, name, tensor) is called for every intermediate (layer=-1 for
    global tensors like the embedding / final norm).
    Returns dict(resid=list of per-layer residual outputs, final_norm, logits).
    """
    T = ids.shape[0]
    d, nH, nKV, hd = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    eps = cfg.rms_norm_eps
    n_rep = nH // nKV

    emb_raw = W.raw("model.embed_tokens.weight")
    x = emb_raw[ids].to(torch.float32)  # (T, d)
    rec(-1, "embed", x)

    pos = torch.arange(T)
    cos, sin = rope_cos_sin(pos, hd, cfg.rope_theta)
    causal = torch.ones(T, T, dtype=torch.bool).triu(1)  # True = masked (future)

    resid = []
    for L in range(cfg.num_hidden_layers):
        p = f"model.layers.{L}."
        r = lambda name, t: (rec(L, name, t), t)[1]  # noqa: E731

        h = r("attn_norm", rms_norm(x, W.get(p + "input_layernorm.weight"), eps))
        q = r("q", (h @ W.get(p + "self_attn.q_proj.weight").T).view(T, nH, hd))
        k = r("k", (h @ W.get(p + "self_attn.k_proj.weight").T).view(T, nKV, hd))
        v = r("v", (h @ W.get(p + "self_attn.v_proj.weight").T).view(T, nKV, hd))
        q = r("q_normed", rms_norm(q, W.get(p + "self_attn.q_norm.weight"), eps))
        k = r("k_normed", rms_norm(k, W.get(p + "self_attn.k_norm.weight"), eps))
        q = r("q_rope", apply_rope(q, cos, sin))
        k = r("k_rope", apply_rope(k, cos, sin))

        # GQA: query head h uses kv head h // n_rep  (== HF repeat_kv)
        kk = k.repeat_interleave(n_rep, dim=1)
        vv = v.repeat_interleave(n_rep, dim=1)
        s = r("scores", torch.einsum("thd,shd->hts", q, kk) * (hd ** -0.5))  # (nH, T, T) unmasked
        probs = r("probs", torch.softmax(s.masked_fill(causal, float("-inf")), dim=-1))
        a = r("attn_heads", torch.einsum("hts,shd->thd", probs, vv))  # (T, nH, hd)
        o = r("o_proj", a.reshape(T, nH * hd) @ W.get(p + "self_attn.o_proj.weight").T)
        x = r("resid_mid", x + o)

        h2 = r("mlp_norm", rms_norm(x, W.get(p + "post_attention_layernorm.weight"), eps))
        g = r("gate", h2 @ W.get(p + "mlp.gate_proj.weight").T)
        u = r("up", h2 @ W.get(p + "mlp.up_proj.weight").T)
        m = r("act", F.silu(g) * u)
        dn = r("down", m @ W.get(p + "mlp.down_proj.weight").T)
        x = r("resid_out", x + dn)
        resid.append(x)
        if free_layer is not None:
            free_layer(L)

    fn = rms_norm(x, W.get("model.norm.weight"), eps)
    rec(-1, "final_norm", fn)
    logits = None
    if want_logits == "all":
        logits = chunked_logits(fn, W, W.lm_head_name())
    elif want_logits == "last":
        logits = chunked_logits(fn[-1:], W, W.lm_head_name())[0]
    return {"resid": resid, "final_norm": fn, "logits": logits}


@torch.no_grad()
def greedy_generate(cfg: Qwen3Cfg, W: Weights, ids: torch.Tensor, n: int, **kw):
    """Greedy continuation by full recomputation (numerically identical to
    KV-cached decoding up to fp error).  Returns list of new ids."""
    out = []
    cur = ids.clone()
    for _ in range(n):
        res = forward(cfg, W, cur, want_logits="last", **kw)
        nxt = int(torch.argmax(res["logits"]))
        out.append(nxt)
        cur = torch.cat([cur, torch.tensor([nxt])])
    return out


def param_breakdown(cfg: Qwen3Cfg) -> dict:
    d, f, hd = cfg.hidden_size, cfg.intermediate_size, cfg.head_dim
    nH, nKV, V, L = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.vocab_size, cfg.num_hidden_layers
    per_layer = {
        "input_layernorm": d,
        "q_proj": d * nH * hd,
        "k_proj": d * nKV * hd,
        "v_proj": d * nKV * hd,
        "q_norm": hd,
        "k_norm": hd,
        "o_proj": nH * hd * d,
        "post_attention_layernorm": d,
        "gate_proj": d * f,
        "up_proj": d * f,
        "down_proj": f * d,
    }
    layer_total = sum(per_layer.values())
    emb = V * d
    total = emb + L * layer_total + d + (0 if cfg.tie_word_embeddings else emb)
    return {
        "embedding": emb,
        "per_layer": per_layer,
        "layer_total": layer_total,
        "layers_total": L * layer_total,
        "final_norm": d,
        "lm_head": 0 if cfg.tie_word_embeddings else emb,
        "total": total,
        "non_embedding": total - emb,
        "kv_cache_bytes_per_token_bf16": L * 2 * nKV * hd * 2,
    }

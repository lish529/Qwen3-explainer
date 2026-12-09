"""
Export every intermediate tensor of the REAL Qwen3 model for the preset
examples.  Runs in GitHub Actions (never needs to run on a dev laptop).

    python export_all.py --models Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B --out ../data

Dev-only mode (random weights with the real shapes, no download, clearly
flagged as fake in index.json so the site shows a big warning):

    python export_all.py --fake qwen3-0.6b --out ../web/static/data --max-examples 2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict, List

import numpy as np
import torch
import yaml

import qwen3_ref as R

HERE = os.path.dirname(os.path.abspath(__file__))
F16_MAX = 60000.0

LAYER_TENSORS = [
    "attn_norm", "q", "k", "v", "q_normed", "k_normed", "q_rope", "k_rope",
    "scores", "probs", "attn_heads", "o_proj", "resid_mid",
    "mlp_norm", "gate", "up", "act", "down", "resid_out",
]

REAL_CONFIGS = {
    "qwen3-0.6b": dict(hidden_size=1024, num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
                       head_dim=128, intermediate_size=3072, vocab_size=151936),
    "qwen3-1.7b": dict(hidden_size=2048, num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
                       head_dim=128, intermediate_size=6144, vocab_size=151936),
}


# --------------------------------------------------------------------------
class BinWriter:
    """Packs tensors into one binary file; f16 unless values overflow f16."""

    def __init__(self):
        self.chunks: List[bytes] = []
        self.offset = 0
        self.entries = []

    def add(self, name: str, t: torch.Tensor, force: str | None = None):
        a = t.detach().to(torch.float32).cpu().numpy()
        amax = float(np.abs(a).max()) if a.size else 0.0
        dtype = force or ("f16" if amax < F16_MAX else "f32")
        buf = (a.astype(np.float16) if dtype == "f16" else a.astype(np.float32)).tobytes()
        pad = (-self.offset) % 4
        if pad:
            self.chunks.append(b"\0" * pad)
            self.offset += pad
        self.entries.append({"name": name, "shape": list(a.shape), "dtype": dtype, "offset": self.offset,
                             "absmax": round(amax, 4)})
        self.chunks.append(buf)
        self.offset += len(buf)

    def write(self, path: str):
        with open(path, "wb") as f:
            for c in self.chunks:
                f.write(c)
        return self.entries


# --------------------------------------------------------------------------
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


BYTE_DECODER = {v: k for k, v in bytes_to_unicode().items()}


class TokInfo:
    def __init__(self, tok):
        self.tok = tok
        self.special = set(getattr(tok, "all_special_ids", []) or [])
        try:
            self.special |= set(tok.added_tokens_decoder.keys())
        except Exception:
            pass

    def encode(self, text: str) -> List[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def info(self, i: int) -> dict:
        piece = self.tok.convert_ids_to_tokens(int(i))
        text = self.tok.decode([int(i)])
        if int(i) in self.special:
            b = piece.encode("utf-8")
            special = True
        else:
            try:
                b = bytes(BYTE_DECODER[c] for c in piece)
            except KeyError:
                b = text.encode("utf-8")
            special = False
        return {"id": int(i), "piece": piece, "text": text, "bytes": b.hex(" "), "special": special}

    def text(self, i: int) -> str:
        return self.tok.decode([int(i)])


class FakeTok:
    """Dev-only stand-in tokenizer (one token per character)."""

    special = set()

    def encode(self, text):
        return [(ord(c) * 7919) % 151000 for c in text][:14]

    def info(self, i):
        return {"id": int(i), "piece": f"t{i}", "text": f"⟨{i % 1000}⟩", "bytes": "", "special": False}

    def text(self, i):
        return f"⟨{int(i) % 1000}⟩"


# --------------------------------------------------------------------------
def topk_list(logits: torch.Tensor, tk, k: int):
    p = torch.softmax(logits.float(), -1)
    v, i = torch.topk(p, k)
    lv = logits[i]
    return [{"id": int(a), "text": tk.text(a), "p": round(float(b), 6), "logit": round(float(c), 4)}
            for a, b, c in zip(i, v, lv)]


def strided(m: torch.Tensor, n=128):
    r = torch.linspace(0, m.shape[0] - 1, min(n, m.shape[0])).round().long()
    c = torch.linspace(0, m.shape[1] - 1, min(n, m.shape[1])).round().long()
    return m[r][:, c]


def stats(m: torch.Tensor, bins=48):
    m = m.float().flatten()
    std = float(m.std())
    mean = float(m.mean())
    lim = max(4 * std, 1e-6)
    h = torch.histc(m.clamp(-lim, lim), bins=bins, min=-lim, max=lim)
    return {"mean": mean, "std": std, "absmax": float(m.abs().max()), "numel": int(m.numel()),
            "hist": {"min": -lim, "max": lim, "counts": [int(x) for x in h.tolist()]}}


# --------------------------------------------------------------------------
def export_weights(cfg: R.Qwen3Cfg, W: R.Weights, out_dir: str):
    os.makedirs(os.path.join(out_dir, "weights"), exist_ok=True)
    meta = {"layers": []}
    g = BinWriter()
    E = W.raw("model.embed_tokens.weight")
    g.add("embed_thumb", strided(E.float()))
    g.add("final_norm", W.get("model.norm.weight"))
    meta["embed_stats"] = stats(E[:: max(1, E.shape[0] // 20000)])
    meta["final_norm_stats"] = stats(W.get("model.norm.weight"))
    meta["global"] = g.write(os.path.join(out_dir, "weights", "global.bin"))
    names = {
        "q_proj": "self_attn.q_proj.weight", "k_proj": "self_attn.k_proj.weight",
        "v_proj": "self_attn.v_proj.weight", "o_proj": "self_attn.o_proj.weight",
        "gate_proj": "mlp.gate_proj.weight", "up_proj": "mlp.up_proj.weight", "down_proj": "mlp.down_proj.weight",
    }
    norms = {"input_layernorm": "input_layernorm.weight", "post_attention_layernorm": "post_attention_layernorm.weight",
             "q_norm": "self_attn.q_norm.weight", "k_norm": "self_attn.k_norm.weight"}
    for L in range(cfg.num_hidden_layers):
        b = BinWriter()
        st = {}
        for short, n in names.items():
            m = W.get(f"model.layers.{L}.{n}")
            b.add(short, strided(m))
            st[short] = stats(m) | {"shape": list(m.shape)}
        for short, n in norms.items():
            v = W.get(f"model.layers.{L}.{n}")
            b.add(short, v)
            st[short] = stats(v) | {"shape": list(v.shape)}
        fn = f"layer_{L:02d}.bin"
        meta["layers"].append({"file": fn, "tensors": b.write(os.path.join(out_dir, "weights", fn)), "stats": st})
    with open(os.path.join(out_dir, "weights", "weights.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False)


def export_example(cfg: R.Qwen3Cfg, W: R.Weights, tk, ex: dict, gen_steps: int, out_dir: str, eos: set):
    os.makedirs(out_dir, exist_ok=True)
    ids = torch.tensor(tk.encode(ex["prompt"]), dtype=torch.long)
    T = len(ids)
    print(f"    [{ex['id']}] T={T}", flush=True)

    # ---------- prefill: everything ----------
    writers: Dict[int, BinWriter] = {L: BinWriter() for L in range(-1, cfg.num_hidden_layers)}

    def rec(L, name, t):
        if L == -1 or name in LAYER_TENSORS:
            writers[L].add(name, t)

    res = R.forward(cfg, W, ids, rec=rec, want_logits="last")
    last_logits = res["logits"]
    writers[-1].add("logits_last", last_logits)

    # ---------- logit lens ----------
    lens = []
    final_top = int(torch.argmax(last_logits))
    norm_w = W.get("model.norm.weight")
    lm = W.lm_head_name()
    lens_track = []
    for L, x in enumerate(res["resid"]):
        lg = R.chunked_logits(R.rms_norm(x, norm_w, cfg.rms_norm_eps), W, lm)  # (T, V)
        pr = torch.softmax(lg, -1)
        rows = []
        for t in range(T):
            v, i = torch.topk(pr[t], 5)
            rows.append([{"id": int(a), "text": tk.text(a), "p": round(float(b), 5)} for a, b in zip(i, v)])
        lens.append(rows)
        rank = int((pr[-1] > pr[-1, final_top]).sum())
        lens_track.append({"p": round(float(pr[-1, final_top]), 6), "rank": rank})

    manifest_tensors = {}
    for L, w in writers.items():
        fn = "global.bin" if L == -1 else f"layer_{L:02d}.bin"
        manifest_tensors[fn] = w.write(os.path.join(out_dir, fn))

    # ---------- decode (greedy) ----------
    dec = BinWriter()
    steps = []
    cur = ids.clone()
    for s in range(gen_steps):
        attn_rows = {}

        def rec2(L, name, t):
            if name == "probs":
                attn_rows[L] = t[:, -1, :].clone()  # (nH, T_s) newest query row

        r2 = R.forward(cfg, W, cur, rec=rec2, want_logits="last")
        lg = r2["logits"]
        nxt = int(torch.argmax(lg))
        dec.add(f"logits_{s}", lg)
        dec.add(f"attn_{s}", torch.stack([attn_rows[L] for L in range(cfg.num_hidden_layers)]))  # (L, nH, T_s)
        steps.append({"step": s, "context_len": int(cur.shape[0]), "token": tk.info(nxt),
                      "topk": topk_list(lg, tk, 30)})
        cur = torch.cat([cur, torch.tensor([nxt])])
        if nxt in eos:
            break
    dec_entries = dec.write(os.path.join(out_dir, "decode.bin"))

    gen_ids = [st["token"]["id"] for st in steps]
    manifest = {
        "id": ex["id"], "title": ex["title"], "prompt": ex["prompt"],
        "tokens": [tk.info(int(i)) for i in ids],
        "generated": [st["token"] for st in steps],
        "generated_text": "".join(tk.text(i) for i in gen_ids),
        "tensors": manifest_tensors,
        "decode": {"file": "decode.bin", "tensors": dec_entries, "steps": steps},
        "logit_lens": lens,
        "logit_lens_track": {"token": tk.info(final_top), "layers": lens_track},
        "top_next": topk_list(last_logits, tk, 50),
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, ensure_ascii=False)
    return {"id": ex["id"], "title": ex["title"], "prompt": ex["prompt"], "n_tokens": T,
            "generated_text": manifest["generated_text"]}


# --------------------------------------------------------------------------
def load_real(repo: str):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    d = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "*.txt"])
    with open(os.path.join(d, "config.json")) as f:
        cfg_d = json.load(f)
    tok = AutoTokenizer.from_pretrained(d)
    eos = {cfg_d.get("eos_token_id", 151645), 151643, 151645}
    return R.Qwen3Cfg.from_dict(cfg_d), R.SafetensorsWeights(d), TokInfo(tok), cfg_d, eos


def load_fake(model_id: str):
    cfg_d = REAL_CONFIGS[model_id] | {"rope_theta": 1e6, "rms_norm_eps": 1e-6, "tie_word_embeddings": True}
    cfg = R.Qwen3Cfg.from_dict(cfg_d)
    g = torch.Generator().manual_seed(0)
    sd = {"model.embed_tokens.weight": torch.randn(cfg.vocab_size, cfg.hidden_size, generator=g, dtype=torch.bfloat16) * 0.02,
          "model.norm.weight": torch.ones(cfg.hidden_size)}
    d, f, hd, nH, nKV = cfg.hidden_size, cfg.intermediate_size, cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads
    for L in range(cfg.num_hidden_layers):
        p = f"model.layers.{L}."
        mk = lambda o, i: (torch.randn(o, i, generator=g) / math.sqrt(i)).to(torch.bfloat16)  # noqa: E731
        sd |= {p + "input_layernorm.weight": torch.ones(d), p + "post_attention_layernorm.weight": torch.ones(d),
               p + "self_attn.q_norm.weight": torch.ones(hd), p + "self_attn.k_norm.weight": torch.ones(hd),
               p + "self_attn.q_proj.weight": mk(nH * hd, d), p + "self_attn.k_proj.weight": mk(nKV * hd, d),
               p + "self_attn.v_proj.weight": mk(nKV * hd, d), p + "self_attn.o_proj.weight": mk(d, nH * hd),
               p + "mlp.gate_proj.weight": mk(f, d), p + "mlp.up_proj.weight": mk(f, d), p + "mlp.down_proj.weight": mk(d, f)}
    return cfg, R.DictWeights(sd), FakeTok(), cfg_d, set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["Qwen/Qwen3-0.6B"])
    ap.add_argument("--fake", nargs="*", default=None, help="dev only: random weights with real shapes")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--examples", default=os.path.join(HERE, "..", "examples.yaml"))
    ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--gen-steps", type=int, default=None)
    ap.add_argument("--skip-weights", action="store_true")
    args = ap.parse_args()

    with open(args.examples) as f:
        exs = yaml.safe_load(f)
    gen_steps = args.gen_steps or exs.get("gen_steps", 8)
    examples = exs["examples"][: args.max_examples]
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    fake = args.fake is not None
    targets = args.fake if fake else args.models
    index = {"fake": fake, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": []}
    for tgt in targets:
        t0 = time.time()
        if fake:
            mid, name, repo = tgt, tgt.replace("qwen3", "Qwen3").replace("b", "B") + " (FAKE)", None
            cfg, W, tk, cfg_d, eos = load_fake(tgt)
        else:
            repo = tgt
            name = repo.split("/")[-1]
            mid = name.lower()
            cfg, W, tk, cfg_d, eos = load_real(repo)
        print(f"== {name}  ({time.time() - t0:.1f}s load)", flush=True)
        mdir = os.path.join(args.out, mid)
        os.makedirs(mdir, exist_ok=True)
        if not args.skip_weights:
            export_weights(cfg, W, mdir)
        ex_meta = []
        for ex in examples:
            ex_meta.append(export_example(cfg, W, tk, ex, gen_steps, os.path.join(mdir, ex["id"]), eos))
        model_meta = {"id": mid, "name": name, "repo": repo, "config": cfg.to_dict(), "hf_config": cfg_d,
                      "params": R.param_breakdown(cfg), "examples": ex_meta}
        with open(os.path.join(mdir, "model.json"), "w") as f:
            json.dump(model_meta, f, ensure_ascii=False, indent=1)
        index["models"].append({"id": mid, "name": name, "repo": repo, "examples": ex_meta,
                                "hidden_size": cfg.hidden_size, "intermediate_size": cfg.intermediate_size})
        print(f"== {name} done in {time.time() - t0:.1f}s", flush=True)
        del W
    with open(os.path.join(args.out, "index.json"), "w") as f:
        json.dump(index, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

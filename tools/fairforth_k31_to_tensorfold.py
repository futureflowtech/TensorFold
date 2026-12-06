#!/usr/bin/env python3
"""Fairforth K3.1 GGUF -> a TensorFold Kimi K3.1 checkpoint.

The trunk is dequantised to BF16; the F5VB expert banks are copied byte for byte.
--check maps the headers of already-downloaded shards without reading tensor data.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import mmap
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

F32, F16, Q6_K, Q8_0, BF16 = 0, 1, 14, 8, 30
Q8_DTYPE = np.dtype([("d", "<f2"), ("q", "i1", (32,))])
Q6_DTYPE = np.dtype([("ql", "u1", (128,)), ("qh", "u1", (64,)), ("sc", "i1", (16,)), ("d", "<f2")])
SHARD_BYTES = 8 * 2**30

# GGUF suffix -> (Kimi name under layers.N, operation).  The residual norms are the layer norms;
# the GGUF stores one score a layer, which is the [1, H] projection the Kimi graph reads.
LAYER = {
    "attn_norm.weight": ("input_layernorm.weight", "bf16"),
    "ffn_norm.weight": ("post_attention_layernorm.weight", "bf16"),
    "attn_res_score.weight": ("self_attention_res_proj.weight", "row"),
    "ffn_res_score.weight": ("mlp_res_proj.weight", "row"),
    "attn_q.weight": ("self_attn.q_proj.weight", "bf16"),
    "attn_k.weight": ("self_attn.k_proj.weight", "bf16"),
    "attn_v.weight": ("self_attn.v_proj.weight", "bf16"),
    "ssm_g.weight": ("self_attn.g_proj.weight", "bf16"),
    "attn_output.weight": ("self_attn.o_proj.weight", "bf16"),
    "ssm_f_a.weight": ("self_attn.f_a_proj.weight", "bf16"),
    "ssm_f_b.weight": ("self_attn.f_b_proj.weight", "bf16"),
    "ssm_beta.weight": ("self_attn.b_proj.weight", "bf16"),
    "ssm_conv1d_q.weight": ("self_attn.q_conv1d.weight", "conv"),
    "ssm_conv1d_k.weight": ("self_attn.k_conv1d.weight", "conv"),
    "ssm_conv1d_v.weight": ("self_attn.v_conv1d.weight", "conv"),
    "ssm_a": ("self_attn.A_log", "alog"),
    "ssm_dt.bias": ("self_attn.dt_bias", "f32"),
    "ssm_norm.weight": ("self_attn.o_norm.weight", "f32"),
    "attn_q_a.weight": ("self_attn.q_a_proj.weight", "bf16"),
    "attn_q_a_norm.weight": ("self_attn.q_a_layernorm.weight", "bf16"),
    "attn_q_b.weight": ("self_attn.q_b_proj.weight", "bf16"),
    "attn_kv_a_mqa.weight": ("self_attn.kv_a_proj_with_mqa.weight", "bf16"),
    "attn_kv_a_norm.weight": ("self_attn.kv_a_layernorm.weight", "bf16"),
    "attn_gate.weight": ("self_attn.g_proj.weight", "bf16"),
    "indexer.attn_k.weight": ("self_attn.indexer.wk.weight", "bf16"),
    "indexer.attn_q_b.weight": ("self_attn.indexer.wq_b.weight", "bf16"),
    "indexer.proj.weight": ("self_attn.indexer.weights_proj.weight", "bf16"),
    "indexer.k_norm.weight": ("self_attn.indexer.k_norm.weight", "bf16"),
    "indexer.k_norm.bias": ("self_attn.indexer.k_norm.bias", "bf16"),
    "ffn_gate.weight": ("mlp.gate_proj.weight", "bf16"),
    "ffn_up.weight": ("mlp.up_proj.weight", "bf16"),
    "ffn_down.weight": ("mlp.down_proj.weight", "bf16"),
    "ffn_gate_inp.weight": ("block_sparse_moe.gate.weight", "bf16"),
    "exp_probs_b.bias": ("block_sparse_moe.gate.e_score_correction_bias", "f32"),
    "ffn_routed_down.weight": ("block_sparse_moe.routed_expert_down_proj.weight", "bf16"),
    "ffn_routed_up.weight": ("block_sparse_moe.routed_expert_up_proj.weight", "bf16"),
    "ffn_routed_norm.weight": ("block_sparse_moe.routed_expert_norm.weight", "bf16"),
    "ffn_gate_shexp.weight": ("block_sparse_moe.shared_experts.gate_proj.weight", "bf16"),
    "ffn_up_shexp.weight": ("block_sparse_moe.shared_experts.up_proj.weight", "bf16"),
    "ffn_down_shexp.weight": ("block_sparse_moe.shared_experts.down_proj.weight", "bf16"),
    "ffn_gate_exps.f5vb": ("f5t/gate", "bank"),
    "ffn_up_exps.f5vb": ("f5t/up", "bank"),
    "ffn_down_exps.f5vb": ("f5t/down", "bank"),
}
GLOBAL = {
    "token_embd.weight": ("embed_tokens.weight", "bf16"),
    "output.weight": ("lm_head.weight", "bf16"),
    "output_norm.weight": ("norm.weight", "bf16"),
    "output_res_score.weight": ("output_attn_res_proj.weight", "row"),
}


def rd(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))


def rs(f):
    return f.read(rd(f, "Q")[0]).decode("utf-8", "replace")


def rv(f, t):
    if t == 8:
        return rs(f)
    if t == 9:
        et, n = rd(f, "IQ")
        return [rv(f, et) for _ in range(n)]
    return rd(f, {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[t])[0]


class GGUF:
    def __init__(self, pattern: str) -> None:
        self.kv, self.tensors, self._maps = {}, {}, {}
        paths = sorted(glob.glob(pattern))
        if not paths:
            raise SystemExit(f"no GGUF files match {pattern!r}")
        split_count, split_no = None, set()
        for path in paths:
            with open(path, "rb") as f:
                if f.read(4) != b"GGUF":
                    raise SystemExit(f"{path}: not a GGUF file")
                _, nt, nkv = rd(f, "IQQ")
                kv = {}
                for _ in range(nkv):
                    k = rs(f)
                    kv[k] = rv(f, rd(f, "I")[0])
                entries = []
                for _ in range(nt):
                    name = rs(f)
                    dims = rd(f, "Q" * rd(f, "I")[0])
                    t, off = rd(f, "IQ")
                    entries.append((name, dims, t, off))
                if kv.get("split.count") is not None:
                    split_count = kv["split.count"]
                    split_no.add(kv.get("split.no"))
                start = f.tell()
                start += (-start) % int(kv.get("general.alignment", 32))
            for k, v in kv.items():
                self.kv.setdefault(k, v)
            for name, dims, t, off in entries:
                self.tensors[name] = (tuple(reversed(dims)), t, path, start + off)
        if split_count is not None:
            if len(paths) != split_count or split_no != set(range(split_count)):
                raise SystemExit(f"{pattern!r}: {len(paths)} shards, ids {sorted(split_no)}, expected {split_count}")

    def map(self, path: str) -> mmap.mmap:
        if path not in self._maps:
            with open(path, "rb") as f:
                self._maps[path] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        return self._maps[path]

    def blocks(self, name: str):
        shape, t, path, off = self.tensors[name]
        n = int(np.prod(shape))
        m = self.map(path)
        if t == Q6_K:
            return np.frombuffer(m, dtype=Q6_DTYPE, count=n // 256, offset=off).reshape(shape[:-1] + (shape[-1] // 256,))
        if t == Q8_0:
            return np.frombuffer(m, dtype=Q8_DTYPE, count=n // 32, offset=off).reshape(shape[:-1] + (shape[-1] // 32,))
        if t == BF16:
            return np.frombuffer(m, dtype="<u2", count=n, offset=off).reshape(shape)
        if t in (F32, F16):
            return np.frombuffer(m, dtype="<f4" if t == F32 else "<f2", count=n, offset=off).reshape(shape)
        raise SystemExit(f"{name}: ggml type {t} is not Q6_K, Q8_0, BF16, F32 or F16")


def q6_values(blocks: np.ndarray) -> np.ndarray:
    """ggml's Q6_K: 256 values a block, d * scale * (q - 32)."""
    ql, qh, sc, d = blocks["ql"], blocks["qh"], blocks["sc"], blocks["d"].astype(np.float32)
    out = np.empty(blocks.shape[:-1] + (blocks.shape[-1], 256), dtype=np.float32)
    for half in range(2):
        for l in range(32):
            is_ = l // 16
            base = half * 128 + l
            q = (
                (ql[..., half * 64 + l] & 0x0F).astype(np.int32)
                | (((qh[..., half * 32 + l] >> 0) & 3).astype(np.int32) << 4),
                (ql[..., half * 64 + 32 + l] & 0x0F).astype(np.int32)
                | (((qh[..., half * 32 + l] >> 2) & 3).astype(np.int32) << 4),
                (ql[..., half * 64 + l] >> 4).astype(np.int32)
                | (((qh[..., half * 32 + l] >> 4) & 3).astype(np.int32) << 4),
                (ql[..., half * 64 + 32 + l] >> 4).astype(np.int32)
                | (((qh[..., half * 32 + l] >> 6) & 3).astype(np.int32) << 4),
            )
            for j, qq in enumerate(q):
                out[..., base + 32 * j] = d * sc[..., half * 8 + is_ + 2 * j] * (qq - 32)
    return out.reshape(blocks.shape[:-1] + (blocks.shape[-1] * 256,))


def q8_values(blocks: np.ndarray) -> np.ndarray:
    v = blocks["d"].astype(np.float32)[..., None] * blocks["q"].astype(np.float32)
    return v.reshape(blocks.shape[:-1] + (blocks.shape[-1] * 32,))


def bf16(a: np.ndarray) -> np.ndarray:
    f = np.ascontiguousarray(a, dtype=np.float32)
    bits = f.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & 1)
    return (rounded >> np.uint32(16)).astype(np.uint16)


def values(g: GGUF, name: str) -> np.ndarray:
    _, t, _, _ = g.tensors[name]
    if t == Q6_K:
        return q6_values(g.blocks(name))
    if t == Q8_0:
        return q8_values(g.blocks(name))
    if t == BF16:
        return (g.blocks(name).astype(np.uint32) << np.uint32(16)).view(np.float32)
    return g.blocks(name).astype(np.float32)


def targets(g: GGUF, gname: str) -> list[tuple[str, str, str]]:
    m = re.match(r"blk\.(\d+)\.(.*)$", gname)
    if not m:
        if gname not in GLOBAL:
            raise SystemExit(f"unmapped tensor {gname}")
        cname, op = GLOBAL[gname]
        return [(cname, op, gname)]
    n, suffix = m.group(1), m.group(2)
    if suffix in ("attn_k_b.weight", "attn_v_b.weight"):
        return []  # fused below, from both sources
    if suffix not in LAYER:
        raise SystemExit(f"unmapped tensor {gname}")
    cname, op = LAYER[suffix]
    if op == "bank":
        return [(cname.replace("gate", f"blk.{n}.ffn_gate_exps.f5vb").replace("up", f"blk.{n}.ffn_up_exps.f5vb").replace("down", f"blk.{n}.ffn_down_exps.f5vb"), "bank", gname)]
    return [(f"layers.{n}.{cname}", op, gname)]


def plan(g: GGUF) -> list[tuple[str, str, str]]:
    out = []
    for gname in g.tensors:
        out.extend(targets(g, gname))
    for gname in g.tensors:
        m = re.match(r"blk\.(\d+)\.(attn_norm|ffn_norm)\.weight$", gname)
        if m:
            n, kind = m.group(1), m.group(2)
            res = "self_attention_res_norm" if kind == "attn_norm" else "mlp_res_norm"
            out.append((f"layers.{n}.{res}.weight", "ones", gname))
        m = re.match(r"blk\.(\d+)\.attn_k_b\.weight$", gname)
        if m:
            n = m.group(1)
            v = f"blk.{n}.attn_v_b.weight"
            if v not in g.tensors:
                raise SystemExit(f"{gname} has no {v}")
            out.append((f"layers.{n}.self_attn.kv_b_proj.weight", "kv_b", f"{gname}|{v}"))
        m = re.match(r"blk\.(\d+)\.attn_v_b\.weight$", gname)
        if m and f"blk.{m.group(1)}.attn_k_b.weight" not in g.tensors:
            raise SystemExit(f"{gname} has no blk.{m.group(1)}.attn_k_b.weight")
    if "output_norm.weight" in g.tensors:
        out.append(("output_attn_res_norm.weight", "ones", "output_norm.weight"))
    return out


def check(g: GGUF) -> int:
    bad = 0
    seen = set()
    for target, op, src in plan(g):
        if target in seen:
            print(f"duplicate target {target} from {src}", file=sys.stderr)
            bad += 1
        seen.add(target)
        if op == "bank":
            shape, t, _, _ = g.tensors[src]
            print(f"{src} -> {target} ({shape[0]} bytes)")
    print(f"{len(g.tensors)} source tensors, {len(seen)} targets, {bad} problems")
    return 1 if bad else 0


class Writer:
    def __init__(self, out: Path) -> None:
        self.out, self.pending, self.size, self.total, self.n, self.index = out, [], 0, 0, 0, {}

    def add(self, name: str, shape: tuple, data: bytes, dtype: str = "BF16") -> None:
        if self.size and self.size + len(data) > SHARD_BYTES:
            self.flush()
        self.pending.append((name, tuple(int(s) for s in shape), data, dtype))
        self.size += len(data)
        self.total += len(data)

    def flush(self) -> None:
        if not self.pending:
            return
        self.n += 1
        fname = f"model-{self.n:05d}.safetensors"
        header, off = {}, 0
        for name, shape, data, dtype in self.pending:
            header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(data)]}
            off += len(data)
        header["__metadata__"] = {"format": "mlx"}
        hb = json.dumps(header, separators=(",", ":")).encode()
        hb += b" " * ((-len(hb)) % 8)
        with open(self.out / (fname + ".part"), "wb") as f:
            f.write(len(hb).to_bytes(8, "little"))
            f.write(hb)
            for _, _, data, _ in self.pending:
                f.write(data)
        os.replace(self.out / (fname + ".part"), self.out / fname)
        self.index.update({p[0]: fname for p in self.pending})
        print(f"wrote {fname} ({off / 2**30:.2f} GiB, {len(self.pending)} tensors)", flush=True)
        self.pending, self.size = [], 0


def hf_name(target: str) -> str:
    """The name the Kimi checkpoint index and safetensors headers use."""
    prefix = "language_model." if target == "lm_head.weight" else "language_model.model."
    return prefix + target


def convert(g: GGUF, out: Path) -> Writer:
    w = Writer(out)
    (out / "f5t").mkdir(parents=True, exist_ok=True)
    for target, op, src in plan(g):
        if op == "bank":
            _, _, path, off = g.tensors[src]
            size = g.tensors[src][0][0]
            m = g.map(path)
            if off + size > len(m):
                raise SystemExit(f"{src}: bank record runs past {path}")
            (out / target).write_bytes(m[off : off + size])
            continue
        a = None
        if op == "kv_b":
            kn, vn = src.split("|")
            k, v = values(g, kn), values(g, vn)
            # GGUF k_b is [head, kv_lora, nope]; v_b is [head, v, kv_lora].
            a = np.concatenate((k.transpose(0, 2, 1), v), axis=1).reshape(-1, k.shape[1])
        elif op == "alog":
            a = np.log(-values(g, src))
        elif op == "conv":
            a = values(g, src)
            if a.ndim != 4 or a.shape[0] != 1:
                raise SystemExit(f"{src}: convolution shape {a.shape} is not [1, W, 1, conv]")
            a = a[0]
        elif op == "ones":
            a = np.ones(values(g, src).shape, dtype=np.float32)
        else:
            a = values(g, src)
            if op == "row":
                a = a.reshape(1, -1)
        f32 = op in ("f32", "alog", "conv")
        w.add(hf_name(target), a.shape,
              a.astype("<f4").tobytes() if f32 else bf16(a).tobytes(),
              "F32" if f32 else "BF16")
    w.flush()
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": w.total}, "weight_map": w.index}, separators=(",", ":"))
    )
    return w


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("gguf", help="a shard glob, e.g. 'Kimi-...-000*-of-00011.gguf'")
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--check", action="store_true", help="map the headers only")
    ap.add_argument("--config", type=Path, help="the base model config.json to copy")
    ap.add_argument("--tokenizer-dir", type=Path, help="the base model tokenizer files to copy")
    a = ap.parse_args()
    g = GGUF(a.gguf)
    if a.check:
        return check(g)
    if a.out is None:
        ap.error("OUT is required without --check")
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.config and not (a.out / "config.json").is_file():
        ap.error("--config is required unless OUT already has config.json")
    convert(g, a.out)
    if a.config:
        (a.out / "config.json").write_bytes(a.config.read_bytes())
    if a.tokenizer_dir:
        for p in a.tokenizer_dir.iterdir():
            if p.is_file() and (p.name.startswith(("tokenizer", "special_tokens", "chat_template", "vocab", "merges")) or p.suffix in (".model", ".tiktoken")):
                (a.out / p.name).write_bytes(p.read_bytes())
    return 0


if __name__ == "__main__":
    sys.exit(main())

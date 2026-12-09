#!/usr/bin/env python3
"""Parallel Fairforth K3.1 GGUF -> TensorFold checkpoint.

The F5VB expert banks are copied byte for byte. The trunk is dequantised to BF16
(F32 for the tensors the native graph reads as F32). Tensor jobs run in a process
pool; bank copies run in parallel threads while those processes dequantise.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import fairforth_k31_to_tensorfold as base  # noqa: E402

DTYPE_BYTES = {"BF16": 2, "F32": 4}
BANK_CHUNK = 64 << 20

_g: base.GGUF | None = None
_targets: list[dict] = []
_shards: list[dict] = []


def product(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def target_info(g: base.GGUF, target: str, op: str, src: str) -> dict:
    if op == "kv_b":
        kn, vn = src.split("|")
        k_shape = g.tensors[kn][0]
        v_shape = g.tensors[vn][0]
        shape = (k_shape[0] * (k_shape[2] + v_shape[1]), k_shape[1])
        return {"name": target, "op": op, "src": src, "shape": shape, "dtype": "BF16"}
    if op == "row":
        shape = (1, product(g.tensors[src][0]))
        return {"name": target, "op": op, "src": src, "shape": shape, "dtype": "BF16"}
    if op == "conv":
        shape = g.tensors[src][0]
        shape = (shape[1], shape[2], shape[3])
        return {"name": target, "op": op, "src": src, "shape": shape, "dtype": "F32"}
    if op == "alog":
        return {"name": target, "op": op, "src": src, "shape": g.tensors[src][0], "dtype": "F32"}
    if op == "f32":
        return {"name": target, "op": op, "src": src, "shape": g.tensors[src][0], "dtype": "F32"}
    if op == "ones":
        return {"name": target, "op": op, "src": src, "shape": g.tensors[src][0], "dtype": "BF16"}
    return {"name": target, "op": op, "src": src, "shape": g.tensors[src][0], "dtype": "BF16"}


def materialize(g: base.GGUF, t: dict) -> bytes:
    op, src = t["op"], t["src"]
    if op == "ones":
        a = np.ones(t["shape"], dtype=np.float32)
    elif op == "kv_b":
        kn, vn = src.split("|")
        k, v = base.values(g, kn), base.values(g, vn)
        a = np.concatenate((k.transpose(0, 2, 1), v), axis=1).reshape(-1, k.shape[1])
    elif op == "alog":
        a = np.log(-base.values(g, src))
    elif op == "conv":
        a = base.values(g, src)
        if a.ndim != 4 or a.shape[0] != 1:
            raise SystemExit(f"{src}: convolution shape {a.shape} is not [1, W, 1, conv]")
        a = a[0]
    else:
        a = base.values(g, src)
        if op == "row":
            a = a.reshape(1, -1)
    if t["dtype"] == "F32":
        return a.astype("<f4").tobytes()
    return base.bf16(a).tobytes()


def worker(index: int) -> int:
    t = _targets[index]
    data = materialize(_g, t)
    if len(data) != t["size"]:
        raise RuntimeError(f"{t['name']}: wrote {len(data)} bytes, expected {t['size']}")
    shard = _shards[t["shard"]]
    at = 8 + shard["header_len"] + t["offset"]
    for pos in range(0, len(data), BANK_CHUNK):
        os.pwrite(shard["fd"], data[pos : pos + BANK_CHUNK], at + pos)
    return index


def copy_bank(dst: str, m, off: int, size: int) -> None:
    view = memoryview(m)[off : off + size]
    with open(dst, "wb") as f:
        done = 0
        while done < size:
            done += f.write(view[done : min(size, done + BANK_CHUNK)])
    view.release()


def checkpoint_name(name: str) -> str:
    return "language_model.lm_head.weight" if name == "lm_head.weight" else "language_model.model." + name


def header_json(entries: list[dict]) -> bytes:
    obj = {}
    for e in entries:
        obj[checkpoint_name(e["name"])] = {
            "dtype": e["dtype"],
            "shape": [int(d) for d in e["shape"]],
            "data_offsets": [e["offset"], e["offset"] + e["size"]],
        }
    obj["__metadata__"] = {"format": "mlx"}
    raw = json.dumps(obj, separators=(",", ":")).encode()
    return raw + b" " * ((-len(raw)) % 8)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("gguf", help="a shard glob, e.g. 'Kimi-...-000*-of-00011.gguf'")
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--check", action="store_true", help="map headers and sizes only")
    ap.add_argument("--config", type=Path, help="the base config.json to copy")
    ap.add_argument("--tokenizer-dir", type=Path, help="the base tokenizer files to copy")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--bank-workers", type=int, default=8)
    ap.add_argument("--shard-gib", type=int, default=8)
    args = ap.parse_args()

    started = time.time()
    g = base.GGUF(args.gguf)
    plan = base.plan(g)
    banks = [p for p in plan if p[1] == "bank"]
    tensors = [target_info(g, *p) for p in plan if p[1] != "bank"]
    for t in tensors:
        t["size"] = product(t["shape"]) * DTYPE_BYTES[t["dtype"]]

    if args.check:
        print(f"{len(g.tensors)} source tensors, {len(tensors)} safetensors targets, {len(banks)} banks")
        print(f"safetensors bytes: {sum(t['size'] for t in tensors) / 2**30:.2f} GiB")
        return 0

    if args.out is None:
        ap.error("OUT is required without --check")
    if not args.config and not (args.out / "config.json").is_file():
        ap.error("--config is required unless OUT already has config.json")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "f5t").mkdir(exist_ok=True)

    shard_limit = args.shard_gib << 30
    shards: list[dict] = []
    current = None
    for t in tensors:
        if current is None or (current["entries"] and current["total"] + t["size"] > shard_limit):
            current = {"entries": [], "total": 0, "header": b"", "header_len": 0, "fd": -1}
            shards.append(current)
        t["shard"] = len(shards) - 1
        t["offset"] = current["total"]
        current["entries"].append(t)
        current["total"] += t["size"]

    index_map = {}
    total_size = 0
    for i, shard in enumerate(shards, 1):
        name = f"model-{i:05d}.safetensors"
        shard["name"] = name
        shard["header"] = header_json(shard["entries"])
        shard["header_len"] = len(shard["header"])
        path = out / name
        with open(path, "wb") as f:
            f.write(len(shard["header"]).to_bytes(8, "little"))
            f.write(shard["header"])
            f.truncate(8 + shard["header_len"] + shard["total"])
        shard["fd"] = os.open(path, os.O_RDWR)
        for e in shard["entries"]:
            index_map[checkpoint_name(e["name"])] = name
        total_size += shard["total"]

    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": index_map}, separators=(",", ":"))
    )

    global _g, _targets, _shards
    _g, _targets, _shards = g, tensors, shards
    print(f"workers: {args.workers} dequant, {args.bank_workers} bank copies", flush=True)
    print(f"tensors: {len(tensors)}, banks: {len(banks)}, shards: {len(shards)}", flush=True)

    bank_futures = []
    ctx = mp.get_context("fork")
    pool = ctx.Pool(args.workers)
    bank_pool = ThreadPoolExecutor(max_workers=args.bank_workers)
    for target, _op, src in banks:
        shape, _kind, path, off = g.tensors[src]
        size = int(shape[0])
        dst = out / target
        dst.parent.mkdir(parents=True, exist_ok=True)
        bank_futures.append(bank_pool.submit(copy_bank, str(dst), g.map(path), off, size))

    done = 0
    try:
        for _ in pool.imap_unordered(worker, range(len(tensors)), chunksize=1):
            done += 1
            if done % 50 == 0 or done == len(tensors):
                print(f"dequant {done}/{len(tensors)}", flush=True)
        for f in bank_futures:
            f.result()
    finally:
        pool.close()
        pool.join()
        bank_pool.shutdown(wait=True)

    for shard in shards:
        os.fsync(shard["fd"])
        os.close(shard["fd"])
    if args.config:
        shutil.copy2(args.config, out / "config.json")
    if args.tokenizer_dir:
        for p in args.tokenizer_dir.iterdir():
            if p.is_file() and (p.name.startswith(("tokenizer", "special_tokens", "chat_template", "vocab", "merges")) or p.suffix in (".model", ".tiktoken")):
                shutil.copy2(p, out / p.name)
    print(f"done in {time.time() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

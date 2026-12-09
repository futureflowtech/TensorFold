#!/usr/bin/env python3
"""Compare a Fairforth GGUF with the TensorFold checkpoint made from it.

Trunk tensors are compared against the exact bytes the converter should have written;
F5VB banks are compared by SHA-256. All work runs in a process pool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "scripts"))
import fairforth_k31_parallel as conv  # noqa: E402

_g: conv.base.GGUF | None = None
_records: list[dict] = []
_maps: dict[str, mmap.mmap] = {}


def load_shards(out: Path) -> tuple[dict, list[dict]]:
    index = json.loads((out / "model.safetensors.index.json").read_text())
    maps: dict[str, mmap.mmap] = {}
    entries: dict[str, dict] = {}
    for shard in sorted(set(index["weight_map"].values())):
        path = out / shard
        f = open(path, "rb")
        hlen = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(hlen))
        data_start = 8 + hlen
        m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        maps[shard] = m
        for name, e in header.items():
            if name == "__metadata__":
                continue
            name = name.removeprefix("language_model.model.").removeprefix("language_model.")
            entries[name] = {
                "shard": shard,
                "begin": int(e["data_offsets"][0]),
                "end": int(e["data_offsets"][1]),
                "dtype": e["dtype"],
                "shape": tuple(int(d) for d in e["shape"]),
                "data_start": data_start,
            }
        f.close()
    return entries, maps


def worker(index: int):
    t = _records[index]
    e = t["gen"]
    expected = conv.materialize(_g, t)
    actual = memoryview(_maps[e["shard"]])[e["data_start"] + e["begin"] : e["data_start"] + e["end"]]
    if len(expected) != len(actual):
        return (t["name"], 0, 0, 0.0, 0.0, 0.0, 1)
    a = np.frombuffer(actual, dtype=np.uint16 if e["dtype"] == "BF16" else np.float32)
    x = np.frombuffer(expected, dtype=np.uint16 if e["dtype"] == "BF16" else np.float32)
    mismatch_bytes = int(np.count_nonzero(a != x))
    if e["dtype"] == "BF16":
        af = (a.astype(np.uint32) << 16).view(np.float32)
        xf = (x.astype(np.uint32) << 16).view(np.float32)
    else:
        af = a.astype(np.float32)
        xf = x.astype(np.float32)
    diff = np.abs(af - xf)
    finite = np.isfinite(diff)
    max_abs = float(diff[finite].max()) if finite.any() else float("inf")
    mean_abs = float(diff[finite].mean()) if finite.any() else float("inf")
    rms = float(np.sqrt(np.mean(np.square(diff[finite])))) if finite.any() else float("inf")
    return (t["name"], int(a.size), mismatch_bytes, max_abs, mean_abs, rms, 0)


def bank_worker(index: int):
    target, src = _records[index]
    shape, _kind, path, off = _g.tensors[src]
    size = int(shape[0])
    src_hash = hashlib.sha256(memoryview(_g.map(path))[off : off + size]).hexdigest()
    with open(target, "rb") as f:
        dst_hash = hashlib.sha256()
        while chunk := f.read(64 << 20):
            dst_hash.update(chunk)
    return target, src_hash == dst_hash.hexdigest(), size


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("gguf")
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--skip-banks", action="store_true")
    args = ap.parse_args()

    global _g, _records, _maps
    _g = conv.base.GGUF(args.gguf)
    gen, maps = load_shards(args.out)
    _maps = maps
    plan = conv.base.plan(_g)
    records = []
    for target, op, src in plan:
        if op == "bank":
            continue
        t = conv.target_info(_g, target, op, src)
        t["size"] = conv.product(t["shape"]) * conv.DTYPE_BYTES[t["dtype"]]
        t["gen"] = gen[target]
        records.append(t)
    _records = records

    ctx = mp.get_context("fork")
    total_elements = total_bad_bytes = 0
    max_abs = mean_abs = rms = 0.0
    with ctx.Pool(args.workers) as pool:
        for i, (name, n, bad, mx, mean, r, err) in enumerate(
            pool.imap_unordered(worker, range(len(records)), chunksize=1), 1
        ):
            if err:
                print(f"SIZE {name}", flush=True)
            total_elements += n
            total_bad_bytes += bad
            max_abs = max(max_abs, mx)
            mean_abs += mean * n
            rms += r * r * n
            if i % 100 == 0 or i == len(records):
                print(f"compare {i}/{len(records)}", flush=True)
    mean_abs = mean_abs / total_elements if total_elements else 0.0
    rms = (rms / total_elements) ** 0.5 if total_elements else 0.0
    print(
        f"TRUNK elements={total_elements} mismatched_bytes={total_bad_bytes} "
        f"max_abs={max_abs:.9g} mean_abs={mean_abs:.9g} rms={rms:.9g}",
        flush=True,
    )

    if not args.skip_banks:
        banks = [(str(args.out / target), src) for target, op, src in plan if op == "bank"]
        _records = banks
        bad = 0
        total = 0
        with ctx.Pool(args.workers) as pool:
            for i, (_target, ok, size) in enumerate(
                pool.imap_unordered(bank_worker, range(len(banks)), chunksize=1), 1
            ):
                total += size
                bad += 0 if ok else 1
                if i % 50 == 0 or i == len(banks):
                    print(f"banks {i}/{len(banks)}", flush=True)
        print(f"BANKS count={len(banks)} bytes={total} mismatched={bad}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

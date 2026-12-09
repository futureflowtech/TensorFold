// F5T1 expert decode: one threadgroup per expert. The record is self-describing; the gauge is rotated once.
#include "kimi_common.h"

struct f5t_header {
  uint magic, version, m, d, L, block, nsec, flags, used, scale, signs, mix, sections, rsv[3];
};

struct f5t_section {
  uint cls, V, B, k, cols, path, seed, table;
};

constant uint F5T_MAX_D = 3584;
constant uint tvm_off[7] = { 0, 0, 4096, 8192, 12288, 14336, 16384 };

static inline uint f5t_seed(device const uchar* p, uint idx, uint w) {
  if (w == 0) return 0;
  const uint bit = idx * w;
  const uint off = bit & 7;
  const uint w0 = p[bit >> 3];
  const uint w1 = off + w > 8 ? p[(bit >> 3) + 1] : 0;
  const uint w2 = off + w > 16 ? p[(bit >> 3) + 2] : 0;
  return ((w0 << 16) | (w1 << 8) | w2) >> (24 - off - w);
}

static inline uint f5t_state(const thread uint* w, uint l, uint B, uint L) {
  const uint end = (l + 1) * B;
  const uint wi = (end - 1) >> 5;
  const uint sh = end - 32 * wi;
  const ulong cat = (ulong(w[wi]) << 32) | w[wi + 1];
  return uint((cat >> (32 - sh)) & ((1ul << L) - 1));
}

kernel void k3_f5t_expert(device const uchar* rec [[buffer(0)]],
                          device const float* x [[buffer(1)]],
                          device float* y [[buffer(2)]],
                          device const float* tvm [[buffer(3)]],
                          uint t [[thread_index_in_threadgroup]],
                          uint nt [[threads_per_threadgroup]]) {
  const device f5t_header& h = *(device const f5t_header*)rec;
  if (h.magic != 0x31543546u || h.version < 1 || h.version > 3 || h.d > F5T_MAX_D) {
    for (uint i = t; i < h.m; i += nt) y[i] = 0.0f;
    return;
  }
  threadgroup float work[F5T_MAX_D];
  threadgroup float tmp[F5T_MAX_D];
  const uint d = h.d;
  for (uint i = t; i < d; i += nt) {
    const bool neg = (rec[h.signs + (i >> 3)] >> (7 - (i & 7))) & 1;
    tmp[i] = neg ? -x[i] : x[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint q = (h.flags & 1u) ? d / (d & -d) : 1u;
  const uint width = d / q;
  const float norm = 1.0f / sqrt(float(width));
  for (uint stride = 1; stride < width; stride *= 2) {
    for (uint i = t; i < d / 2; i += nt) {
      const uint lo = 2 * (i & -stride) + (i & (stride - 1));
      const float a = tmp[lo];
      const float b = tmp[lo + stride];
      tmp[lo] = a + b;
      tmp[lo + stride] = a - b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const device float* mix = (device const float*)(rec + h.mix);
  for (uint i = t; i < width; i += nt) {
    float n[7];
    for (uint j = 0; j < q; ++j) n[j] = tmp[j * width + i] * norm;
    for (uint k = 0; k < q; ++k) {
      float v = n[0];
      if (h.flags & 1u) {
        v = 0.0f;
        for (uint j = 0; j < q; ++j) v = fma(mix[k * q + j], n[j], v);
      }
      work[k * width + i] = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device float* scale = (device const float*)(rec + h.scale);
  const float gain = (h.flags & 4u) ? as_type<float>(h.rsv[0]) : 1.0f;
  for (uint i = t; i < d; i += nt) work[i] = work[i] * (scale[i] * gain);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device f5t_section* sec = (device const f5t_section*)(rec + h.sections);
  const uint L = h.L, block = h.block, m = h.m;
  for (uint row = t; row < m; row += nt) {
    float acc = 0.0f;
    for (uint qq = 0; qq < h.nsec; ++qq) {
      const device f5t_section& s = sec[qq];
      if (s.k > d || ((h.version == 3 && (h.flags & 128u)) && s.cls > 6)) continue;
      const uint np = m / (32 * s.V);
      const uint pk = row / (32 * s.V);
      if (pk >= np) continue;
      const uint lane = (row % (32 * s.V)) / s.V;
      const uint comp = row % s.V;
      const uint start = (pk * 32 * s.V) % block == 0;
      const device uint* path = (device const uint*)(rec + s.path);
      const device uchar* seed = rec + s.seed;
      const device float* table = (h.version == 3 && (h.flags & 128u))
          ? tvm + tvm_off[s.cls]
          : (device const float*)(rec + s.table);
      for (uint j = 0; j < s.k; ++j) {
        uint w[9];
        w[0] = start ? f5t_seed(seed, (pk * 32 * s.V / block) * s.k + j, L - s.B)
                     : path[(pk - 1) * s.k * s.B + (j + 1) * s.B - 1];
        for (uint z = 0; z < s.B; ++z) w[z + 1] = path[pk * s.k * s.B + j * s.B + z];
        const uint col = *(device const uint*)(rec + s.cols + 4 * j);
        acc = fma(table[f5t_state(w, lane, s.B, L) * s.V + comp], work[col], acc);
      }
    }
    y[row] = acc;
  }
}

// Slot pass: one threadgroup per active expert, every routed pair, bf16 in/out, rows past m zeroed to M.
struct F5tArgs {
  uint pairs, M, latent, moe_inter, topk;
  float beta, lin;
};


static inline float f5t_row_value(device const uchar* rec, threadgroup const float* work, uint row,
                                  device const float* tvm, uint M) {
  const device f5t_header& h = *(device const f5t_header*)rec;
  const device f5t_section* sec = (device const f5t_section*)(rec + h.sections);
  const uint L = h.L, block = h.block, m = min(h.m, M);
  if (row >= m) return 0.0f;
  float acc = 0.0f;
  for (uint qq = 0; qq < h.nsec; ++qq) {
    const device f5t_section& s = sec[qq];
    if (s.k > h.d || ((h.version == 3 && (h.flags & 128u)) && s.cls > 6)) continue;
    const uint np = m / (32 * s.V);
    const uint pk = row / (32 * s.V);
    if (pk >= np) continue;
    const uint lane = (row % (32 * s.V)) / s.V;
    const uint comp = row % s.V;
    const uint start = (pk * 32 * s.V) % block == 0;
    const device uint* path = (device const uint*)(rec + s.path);
    const device uchar* seed = rec + s.seed;
    const device float* table = (h.version == 3 && (h.flags & 128u))
        ? tvm + tvm_off[s.cls]
        : (device const float*)(rec + s.table);
    for (uint j = 0; j < s.k; ++j) {
      uint w[9];
      w[0] = start ? f5t_seed(seed, (pk * 32 * s.V / block) * s.k + j, L - s.B)
                   : path[(pk - 1) * s.k * s.B + (j + 1) * s.B - 1];
      for (uint z = 0; z < s.B; ++z) w[z + 1] = path[pk * s.k * s.B + j * s.B + z];
      const uint col = *(device const uint*)(rec + s.cols + 4 * j);
      acc = fma(table[f5t_state(w, lane, s.B, L) * s.V + comp], work[col], acc);
    }
  }
  return acc;
}

static inline void f5t_decode_bf16_range(device const uchar* rec, device const bfloat* x, device bfloat* y,
                                         device const float* tvm, uint M, threadgroup float* work,
                                         threadgroup float* tmp, uint t, uint nt,
                                         uint row_begin, uint row_end) {
  const device f5t_header& h = *(device const f5t_header*)rec;
  if (h.magic != 0x31543546u || h.version < 1 || h.version > 3 || h.d > F5T_MAX_D || h.d == 0) {
    for (uint i = t; i < M; i += nt) y[i] = bfloat(0.0f);
    return;
  }
  const uint d = h.d;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = t; i < d; i += nt) {
    const bool neg = (rec[h.signs + (i >> 3)] >> (7 - (i & 7))) & 1;
    const float v = float(x[i]);
    tmp[i] = neg ? -v : v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint q = (h.flags & 1u) ? d / (d & -d) : 1u;
  const uint width = d / q;
  const float norm = 1.0f / sqrt(float(width));
  for (uint stride = 1; stride < width; stride *= 2) {
    for (uint i = t; i < d / 2; i += nt) {
      const uint lo = 2 * (i & -stride) + (i & (stride - 1));
      const float a = tmp[lo];
      const float b = tmp[lo + stride];
      tmp[lo] = a + b;
      tmp[lo + stride] = a - b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const device float* mix = (device const float*)(rec + h.mix);
  for (uint i = t; i < width; i += nt) {
    float n[7];
    for (uint j = 0; j < q; ++j) n[j] = tmp[j * width + i] * norm;
    for (uint k = 0; k < q; ++k) {
      float v = n[0];
      if (h.flags & 1u) {
        v = 0.0f;
        for (uint j = 0; j < q; ++j) v = fma(mix[k * q + j], n[j], v);
      }
      work[k * width + i] = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device float* scale = (device const float*)(rec + h.scale);
  const float gain = (h.flags & 4u) ? as_type<float>(h.rsv[0]) : 1.0f;
  for (uint i = t; i < d; i += nt) work[i] = work[i] * (scale[i] * gain);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device f5t_section* sec = (device const f5t_section*)(rec + h.sections);
  const uint L = h.L, block = h.block, m = min(h.m, M);
  bool packed = true;
  for (uint qq = 0; qq < h.nsec; ++qq) if (sec[qq].V != 4 && sec[qq].V != 2) packed = false;
  for (uint row0 = row_begin + 4 * t; row0 < row_end; row0 += 4 * nt) {
    if (!packed || row0 + 4 > m) {
      for (uint r = 0; r < 4; ++r) {
        const uint row = row0 + r;
        if (row < M) y[row] = bfloat(f5t_row_value(rec, work, row, tvm, M));
      }
      continue;
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint qq = 0; qq < h.nsec; ++qq) {
      const device f5t_section& s = sec[qq];
      if (s.k > d || ((h.version == 3 && (h.flags & 128u)) && s.cls > 6)) continue;
      const uint np = m / (32 * s.V);
      const uint pk = row0 / (32 * s.V);
      if (pk >= np) continue;
      const uint start = (pk * 32 * s.V) % block == 0;
      const device uint* path = (device const uint*)(rec + s.path);
      const device uchar* seed = rec + s.seed;
      const device float* table = (h.version == 3 && (h.flags & 128u))
          ? tvm + tvm_off[s.cls]
          : (device const float*)(rec + s.table);
      if (s.V == 4) {
        const uint lane = (row0 % 128) / 4;
        const uint end = (lane + 1) * s.B;
        const uint wi = (end - 1) >> 5;
        const uint sh = end - 32 * wi;
        for (uint j = 0; j < s.k; ++j) {
          const uint base = pk * s.k * s.B + j * s.B;
          const uint w0 = wi == 0
              ? (start ? f5t_seed(seed, (pk * 128 / block) * s.k + j, L - s.B)
                       : path[(pk - 1) * s.k * s.B + (j + 1) * s.B - 1])
              : path[base + wi - 1];
          const uint w1 = path[base + wi];
          const uint st = uint(((ulong(w0) << 32 | w1) >> (32 - sh)) & ((1ul << L) - 1));
          const uint col = *(device const uint*)(rec + s.cols + 4 * j);
          const device float* wt = table + st * 4;
          const float xv = work[col];
          a0 = fma(wt[0], xv, a0);
          a1 = fma(wt[1], xv, a1);
          a2 = fma(wt[2], xv, a2);
          a3 = fma(wt[3], xv, a3);
        }
      } else {
        const uint lane0 = (row0 % 64) / 2;
        const uint end0 = (lane0 + 1) * s.B, end1 = (lane0 + 2) * s.B;
        const uint wi0 = (end0 - 1) >> 5, wi1 = (end1 - 1) >> 5;
        const uint sh0 = end0 - 32 * wi0, sh1 = end1 - 32 * wi1;
        for (uint j = 0; j < s.k; ++j) {
          const uint base = pk * s.k * s.B + j * s.B;
          const uint prev = start ? f5t_seed(seed, (pk * 64 / block) * s.k + j, L - s.B)
                                  : path[(pk - 1) * s.k * s.B + (j + 1) * s.B - 1];
          const uint w00 = wi0 == 0 ? prev : path[base + wi0 - 1];
          const uint w01 = path[base + wi0];
          const uint w10 = wi1 == 0 ? prev : path[base + wi1 - 1];
          const uint w11 = path[base + wi1];
          const uint st0 = uint(((ulong(w00) << 32 | w01) >> (32 - sh0)) & ((1ul << L) - 1));
          const uint st1 = uint(((ulong(w10) << 32 | w11) >> (32 - sh1)) & ((1ul << L) - 1));
          const uint col = *(device const uint*)(rec + s.cols + 4 * j);
          const device float* v0 = table + st0 * 2;
          const device float* v1 = table + st1 * 2;
          const float xv = work[col];
          a0 = fma(v0[0], xv, a0);
          a1 = fma(v0[1], xv, a1);
          a2 = fma(v1[0], xv, a2);
          a3 = fma(v1[1], xv, a3);
        }
      }
    }
    y[row0] = bfloat(a0);
    y[row0 + 1] = bfloat(a1);
    y[row0 + 2] = bfloat(a2);
    y[row0 + 3] = bfloat(a3);
  }
}

static inline void f5t_decode_bf16(device const uchar* rec, device const bfloat* x, device bfloat* y,
                                   device const float* tvm, uint M, threadgroup float* work,
                                   threadgroup float* tmp, uint t, uint nt) {
  f5t_decode_bf16_range(rec, x, y, tvm, M, work, tmp, t, nt, 0, M);
}

static inline void f5t_slot_tiled(device const uchar* bank, device const ulong* refs,
                                  device const bfloat* x, device const uint* slots, device const uint* nslots,
                                  device const uint* pairs, device bfloat* out, constant F5tArgs& a,
                                  device const float* tvm, uint tile_rows, threadgroup float* work,
                                  threadgroup float* tmp, uint slot, uint tile, uint t, uint nt) {
  if (slot >= nslots[0]) return;
  const uint begin = tile * tile_rows;
  if (begin >= a.M) return;
  const uint end = min(begin + tile_rows, a.M);
  const uint e = slots[3 * slot], first = slots[3 * slot + 1], count = slots[3 * slot + 2];
  const device uchar* rec = bank + refs[e];
  for (uint r = 0; r < count; ++r) {
    const uint p = pairs[first + r];
    f5t_decode_bf16_range(rec, x + (p / a.topk) * a.latent, out + p * a.M, tvm, a.M,
                          work, tmp, t, nt, begin, end);
  }
}

kernel void k3_f5t_up_tiled(device const uchar* bank [[buffer(0)]], device const ulong* refs [[buffer(1)]],
                            device const bfloat* lat [[buffer(2)]], device const uint* slots [[buffer(3)]],
                            device const uint* nslots [[buffer(4)]], device const uint* pairs [[buffer(5)]],
                            device bfloat* out [[buffer(6)]], constant F5tArgs& a [[buffer(7)]],
                            device const float* tvm [[buffer(8)]], constant uint& tile_rows [[buffer(9)]],
                            constant uint& slot_count [[buffer(10)]],
                            uint st [[threadgroup_position_in_grid]],
                            uint t [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
  threadgroup float work[F5T_MAX_D], tmp[F5T_MAX_D];
  const uint tile = st / slot_count, slot = st - tile * slot_count;
  f5t_slot_tiled(bank, refs, lat, slots, nslots, pairs, out, a, tvm, tile_rows, work, tmp, slot, tile, t, nt);
}

kernel void k3_f5t_down_tiled(device const uchar* bank [[buffer(0)]], device const ulong* refs [[buffer(1)]],
                              device const bfloat* act [[buffer(2)]], device const uint* slots [[buffer(3)]],
                              device const uint* nslots [[buffer(4)]], device const uint* pairs [[buffer(5)]],
                              device bfloat* out [[buffer(6)]], constant F5tArgs& a [[buffer(7)]],
                              device const float* tvm [[buffer(8)]], constant uint& tile_rows [[buffer(9)]],
                              constant uint& slot_count [[buffer(10)]],
                              uint st [[threadgroup_position_in_grid]],
                              uint t [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
  threadgroup float work[F5T_MAX_D], tmp[F5T_MAX_D];
  const uint tile = st / slot_count, slot = st - tile * slot_count;
  f5t_slot_tiled(bank, refs, act, slots, nslots, pairs, out, a, tvm, tile_rows, work, tmp, slot, tile, t, nt);
}

kernel void k3_f5t_up(device const uchar* bank [[buffer(0)]], device const ulong* refs [[buffer(1)]],
                      device const bfloat* lat [[buffer(2)]], device const uint* slots [[buffer(3)]],
                      device const uint* nslots [[buffer(4)]], device const uint* pairs [[buffer(5)]],
                      device bfloat* out [[buffer(6)]], constant F5tArgs& a [[buffer(7)]],
                      device const float* tvm [[buffer(8)]],
                      uint slot [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                      uint nt [[threads_per_threadgroup]]) {
  if (slot >= nslots[0]) return;
  const uint e = slots[3 * slot], first = slots[3 * slot + 1], count = slots[3 * slot + 2];
  const device uchar* rec = bank + refs[e];
  threadgroup float work[F5T_MAX_D], tmp[F5T_MAX_D];
  for (uint r = 0; r < count; ++r) {
    const uint p = pairs[first + r];
    f5t_decode_bf16(rec, lat + (p / a.topk) * a.latent, out + p * a.M, tvm, a.M, work, tmp, t, nt);
  }
}

kernel void k3_f5t_down(device const uchar* bank [[buffer(0)]], device const ulong* refs [[buffer(1)]],
                        device const bfloat* act [[buffer(2)]], device const uint* slots [[buffer(3)]],
                        device const uint* nslots [[buffer(4)]], device const uint* pairs [[buffer(5)]],
                        device bfloat* out [[buffer(6)]], constant F5tArgs& a [[buffer(7)]],
                        device const float* tvm [[buffer(8)]],
                        uint slot [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                        uint nt [[threads_per_threadgroup]]) {
  if (slot >= nslots[0]) return;
  const uint e = slots[3 * slot], first = slots[3 * slot + 1], count = slots[3 * slot + 2];
  const device uchar* rec = bank + refs[e];
  threadgroup float work[F5T_MAX_D], tmp[F5T_MAX_D];
  for (uint r = 0; r < count; ++r) {
    const uint p = pairs[first + r];
    f5t_decode_bf16(rec, act + p * a.moe_inter, out + p * a.M, tvm, a.M, work, tmp, t, nt);
  }
}

kernel void k3_f5t_situ(device const bfloat* gate [[buffer(0)]], device const bfloat* up [[buffer(1)]],
                        device bfloat* out [[buffer(2)]], constant F5tArgs& a [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
  if (i >= a.pairs * a.M) return;
  out[i] = bfloat(k3_situ(float(gate[i]), float(up[i]), a.beta, a.lin));
}

//! The F5T Metal boundary: only the five codec pipelines, their arguments and the bank.
const std = @import("std");
const mtl = @import("metal");
const bank_mod = @import("../f5t_bank.zig");
const kernels = @import("../kernels.zig");

pub const Bank = bank_mod.Bank;
pub const Ref = kernels.Ref;
pub const Args = kernels.F5tArgs;

/// The pipelines an F5T bank needs; no K3 trunk pipeline is loaded.
pub const Pipelines = struct {
    up: mtl.Pipeline,
    down: mtl.Pipeline,
    up_tiled: mtl.Pipeline,
    down_tiled: mtl.Pipeline,
    situ: mtl.Pipeline,
    expert: mtl.Pipeline,

    pub fn init(device: mtl.Device, lib: mtl.Library) !Pipelines {
        return .{
            .up = try mtl.Pipeline.init(device, lib, "k3_f5t_up", false),
            .down = try mtl.Pipeline.init(device, lib, "k3_f5t_down", false),
            .up_tiled = try mtl.Pipeline.init(device, lib, "k3_f5t_up_tiled", false),
            .down_tiled = try mtl.Pipeline.init(device, lib, "k3_f5t_down_tiled", false),
            .situ = try mtl.Pipeline.init(device, lib, "k3_f5t_situ", false),
            .expert = try mtl.Pipeline.init(device, lib, "k3_f5t_expert", false),
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.up.deinit();
        p.down.deinit();
        p.up_tiled.deinit();
        p.down_tiled.deinit();
        p.situ.deinit();
        p.expert.deinit();
    }
};

fn bankPass(e: mtl.ComputeEncoder, p: mtl.Pipeline, bank: Ref, refs: Ref, tvm: Ref, x: Ref, slots: Ref, nslots: Ref, pairs: Ref, out: Ref, max_slots: u32, a: Args) void {
    e.setPipeline(p);
    e.setBuffer(bank.buf, bank.off, 0);
    e.setBuffer(refs.buf, refs.off, 1);
    e.setBuffer(x.buf, x.off, 2);
    e.setBuffer(slots.buf, slots.off, 3);
    e.setBuffer(nslots.buf, nslots.off, 4);
    e.setBuffer(pairs.buf, pairs.off, 5);
    e.setBuffer(out.buf, out.off, 6);
    e.setValue(a, 7);
    e.setBuffer(tvm.buf, tvm.off, 8);
    e.dispatchGroups(mtl.Size.of(max_slots, 1, 1), mtl.Size.of(@intCast(@min(1024, p.maxThreads())), 1, 1));
}

fn bankPassTiled(e: mtl.ComputeEncoder, p: mtl.Pipeline, bank: Ref, refs: Ref, tvm: Ref, x: Ref, slots: Ref, nslots: Ref, pairs: Ref, out: Ref, max_slots: u32, tile_rows: u32, a: Args) void {
    e.setPipeline(p);
    e.setBuffer(bank.buf, bank.off, 0);
    e.setBuffer(refs.buf, refs.off, 1);
    e.setBuffer(x.buf, x.off, 2);
    e.setBuffer(slots.buf, slots.off, 3);
    e.setBuffer(nslots.buf, nslots.off, 4);
    e.setBuffer(pairs.buf, pairs.off, 5);
    e.setBuffer(out.buf, out.off, 6);
    e.setValue(a, 7);
    e.setBuffer(tvm.buf, tvm.off, 8);
    e.setValue(tile_rows, 9);
    e.setValue(max_slots, 10);
    e.dispatchGroups(mtl.Size.of(max_slots * ((a.M + tile_rows - 1) / tile_rows), 1, 1), mtl.Size.of(@intCast(@min(1024, p.maxThreads())), 1, 1));
}

fn situ(e: mtl.ComputeEncoder, p: mtl.Pipeline, gate: Ref, up_ref: Ref, a: Args) void {
    e.setPipeline(p);
    e.setBuffer(gate.buf, gate.off, 0);
    e.setBuffer(up_ref.buf, up_ref.off, 1);
    e.setBuffer(gate.buf, gate.off, 2);
    e.setValue(a, 3);
    e.dispatchThreads(mtl.Size.of(a.pairs * a.M, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Gate and up through their banks, then SiTU in place of `act`.
pub fn up(p: Pipelines, e: mtl.ComputeEncoder, gate: Ref, gate_refs: Ref, gate_tvm: Ref, up_bank: Ref, up_refs: Ref, up_tvm: Ref, lat: Ref, slots: Ref, nslots: Ref, pairs: Ref, act: Ref, up_out: Ref, max_slots: u32, a: Args) void {
    bankPass(e, p.up, gate, gate_refs, gate_tvm, lat, slots, nslots, pairs, act, max_slots, a);
    bankPass(e, p.up, up_bank, up_refs, up_tvm, lat, slots, nslots, pairs, up_out, max_slots, a);
    situ(e, p.situ, act, up_out, a);
}

/// Down through its bank: x is each pair's activation, y is the pair's latent row.
pub fn down(p: Pipelines, e: mtl.ComputeEncoder, b: Ref, refs: Ref, tvm: Ref, act: Ref, slots: Ref, nslots: Ref, pairs: Ref, out: Ref, max_slots: u32, a: Args) void {
    bankPass(e, p.down, b, refs, tvm, act, slots, nslots, pairs, out, max_slots, a);
}

/// Gate and up in row tiles, then SiTU in place of `act`.
pub fn upTiled(p: Pipelines, e: mtl.ComputeEncoder, gate: Ref, gate_refs: Ref, gate_tvm: Ref, up_bank: Ref, up_refs: Ref, up_tvm: Ref, lat: Ref, slots: Ref, nslots: Ref, pairs: Ref, act: Ref, up_out: Ref, max_slots: u32, tile_rows: u32, a: Args) void {
    bankPassTiled(e, p.up_tiled, gate, gate_refs, gate_tvm, lat, slots, nslots, pairs, act, max_slots, tile_rows, a);
    bankPassTiled(e, p.up_tiled, up_bank, up_refs, up_tvm, lat, slots, nslots, pairs, up_out, max_slots, tile_rows, a);
    situ(e, p.situ, act, up_out, a);
}

/// Down in row tiles.
pub fn downTiled(p: Pipelines, e: mtl.ComputeEncoder, b: Ref, refs: Ref, tvm: Ref, act: Ref, slots: Ref, nslots: Ref, pairs: Ref, out: Ref, max_slots: u32, tile_rows: u32, a: Args) void {
    bankPassTiled(e, p.down_tiled, b, refs, tvm, act, slots, nslots, pairs, out, max_slots, tile_rows, a);
}

/// One expert record, the whole matrix-vector product.
pub fn expert(p: Pipelines, e: mtl.ComputeEncoder, rec: Ref, x: Ref, y: Ref, tvm: Ref, threads: u32) void {
    e.setPipeline(p.expert);
    e.setBuffer(rec.buf, rec.off, 0);
    e.setBuffer(x.buf, x.off, 1);
    e.setBuffer(y.buf, y.off, 2);
    e.setBuffer(tvm.buf, tvm.off, 3);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(threads, 1, 1));
}

//! Fused assignment: bf16 `mma.sync.m16n8k16` tiles fed by `ldmatrix`, with `cp.async` double
//! buffering and a per-row running top-2 in registers. Nothing of size n x k is written.

use super::assign_big::Shape;

pub const BLOCK_ROWS: usize = 64;
pub const BLOCK_CENTROIDS: usize = 64;
pub const THREADS: usize = 128;
/// K chunk of the default variants; also the padding unit of the bf16 buffers.
pub const BLOCK_K: usize = 64;

/// What the kernel does with a finished 64 x 64 tile of dot products.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Epilogue {
    /// Store the raw dot products (used to test the mma and ldmatrix fragment mapping).
    Dots,
    /// Keep the nearest and second-nearest centroid per row.
    Top2,
}

/// How tiles reach shared memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loads {
    /// Plain loads and stores, one stage, K chunk 32 (the reference for the pipelined variants).
    Plain,
    /// `cp.async`, two stages, K chunk 32.
    Async,
    /// `cp.async`, four stages, K chunk 32.
    Deep4,
    /// `cp.async`, three stages, K chunk 64 (dynamic shared memory above 48 KB).
    Deep3K64,
    /// Plain loads, one stage, K chunk 64.
    PlainK64,
    /// `cp.async`, two stages, K chunk 64.
    Async2K64,
    /// 128 x 128 tile, 4 x 2 warps of 32 x 64, swizzled, K chunk 64, two stages.
    Big2K64,
    /// 128 x 128 tile, 4 x 2 warps of 32 x 64, swizzled, K chunk 64, three stages.
    Big3K64,
    /// 128 x 64 tile, 4 x 1 warps of 32 x 64, swizzled, K chunk 64, two stages.
    Big64N,
    /// 128 x 64 tile, 4 x 1 warps of 32 x 64, swizzled, K chunk 64, three stages.
    Big64N3,
}

impl Loads {
    /// The tiling of the large-tile variants.
    pub fn big(self) -> Option<Shape> {
        let shape = |warps_m, warps_n, wm, wn, bk, stages, min_blocks| Shape {
            warps_m,
            warps_n,
            wm,
            wn,
            bk,
            stages,
            min_blocks,
        };
        match self {
            Loads::Big2K64 => Some(shape(4, 2, 2, 8, 64, 2, 2)),
            Loads::Big3K64 => Some(shape(4, 2, 2, 8, 64, 3, 1)),
            Loads::Big64N => Some(shape(4, 1, 2, 8, 64, 2, 3)),
            Loads::Big64N3 => Some(shape(4, 1, 2, 8, 64, 3, 2)),
            _ => None,
        }
    }

    pub fn block_rows(self) -> usize {
        self.big().map_or(BLOCK_ROWS, Shape::block_rows)
    }

    pub fn threads(self) -> usize {
        self.big().map_or(THREADS, Shape::threads)
    }

    pub fn stages(self) -> usize {
        if let Some(shape) = self.big() {
            return shape.stages;
        }
        match self {
            Loads::Plain | Loads::PlainK64 => 1,
            Loads::Async | Loads::Async2K64 => 2,
            Loads::Deep4 => 4,
            _ => 3,
        }
    }

    pub fn block_k(self) -> usize {
        if let Some(shape) = self.big() {
            return shape.bk;
        }
        match self {
            Loads::Plain | Loads::Async | Loads::Deep4 => 32,
            _ => 64,
        }
    }

    pub fn asynchronous(self) -> bool {
        !matches!(self, Loads::Plain | Loads::PlainK64)
    }

    /// Row stride in bytes: the K chunk plus 16 bytes of padding against bank conflicts.
    pub fn stride_bytes(self) -> usize {
        self.block_k() * 2 + 16
    }

    pub fn tile_bytes(self) -> usize {
        BLOCK_ROWS * self.stride_bytes()
    }

    pub fn shared_bytes(self) -> usize {
        if let Some(shape) = self.big() {
            return shape.shared_bytes();
        }
        self.stages() * 2 * self.tile_bytes()
    }

    pub fn tag(self) -> &'static str {
        match self {
            Loads::Plain => "plain",
            Loads::Async => "async",
            Loads::Deep4 => "deep4",
            Loads::Deep3K64 => "deep3k64",
            Loads::PlainK64 => "plaink64",
            Loads::Async2K64 => "async2k64",
            Loads::Big2K64 => "big2k64",
            Loads::Big3K64 => "big3k64",
            Loads::Big64N => "big64n",
            Loads::Big64N3 => "big64n3",
        }
    }
}

/// Padded row length of the bf16 buffers: a multiple of 64 so every variant can read it.
pub fn padded_d(d: usize) -> usize {
    d.div_ceil(BLOCK_K) * BLOCK_K
}

pub fn padded_k(k: usize) -> usize {
    k.div_ceil(BLOCK_CENTROIDS) * BLOCK_CENTROIDS
}

pub fn name(d: usize, epilogue: Epilogue, loads: Loads) -> String {
    let e = if epilogue == Epilogue::Dots {
        "dots"
    } else {
        "top2"
    };
    format!("assign_{e}_{}_d{d}", loads.tag())
}

pub(super) struct Text(pub(super) String);

impl Text {
    pub(super) fn line(&mut self, text: impl AsRef<str>) {
        self.0.push_str("    ");
        self.0.push_str(text.as_ref());
        self.0.push('\n');
    }

    pub(super) fn label(&mut self, name: &str) {
        self.0.push_str(name);
        self.0.push_str(":\n");
    }
}

/// Parameters, in order: x (bf16 rows, stride padded_d), ids (u32), cent (bf16 rows, k_pad rows),
/// norms (f32, k_pad, +inf on padding), out_a, out_b, out_c, batch, k_pad.
/// Top2: out_a = best score f32, out_b = best label u32, out_c = margin (second - best) f32.
/// Dots: out_a = f32 matrix `[grid * 64][k_pad]`; out_b and out_c are unused.
/// Shared memory is dynamic: launch with `Loads::shared_bytes` bytes.
pub fn assign(d: usize, epilogue: Epilogue, loads: Loads) -> String {
    if let Some(shape) = loads.big() {
        return super::assign_big::emit(d, epilogue, shape, &name(d, epilogue, loads));
    }
    let d_pad = padded_d(d);
    let bk = loads.block_k();
    let stages = loads.stages();
    let kc_total = d_pad / bk;
    let asynchronous = loads.asynchronous();
    let parts = bk / 8;
    let chunks = BLOCK_ROWS * parts / THREADS;
    let mut t = Text(String::new());
    t.0.push_str(".version 7.0\n.target sm_80\n.address_size 64\n\n");
    t.0.push_str(&format!(
        ".extern .shared .align 16 .b8 smem[];\n\n.visible .entry {}(\n    .param .u64 x_ptr,\n    .param .u64 ids_ptr,\n    .param .u64 cent_ptr,\n    .param .u64 norm_ptr,\n    .param .u64 out_a,\n    .param .u64 out_b,\n    .param .u64 out_c,\n    .param .u32 batch,\n    .param .u32 k_pad\n)\n{{\n",
        name(d, epilogue, loads)
    ));
    t.line(".reg .pred %p<16>;");
    t.line(".reg .b32 %t, %lane, %warp, %g, %tq, %r0, %batch, %kpad, %ntiles, %total, %it, %kc, %nt, %ikc, %int, %stage, %istage, %tmp, %tmp2, %tmp3, %partc, %sbase, %sa, %sb, %koff, %col, %grow, %addr, %rowbase;");
    t.line(".reg .b32 %row<4>, %id<4>;");
    t.line(".reg .b32 %a<4>, %b<4>, %l<4>;");
    t.line(".reg .b64 %x, %ids, %cent, %norm, %oa, %ob, %oc, %xa<4>, %rd<6>;");
    t.line(".reg .f32 %c<32>;");
    t.line(".reg .f32 %b1a, %b2a, %b1b, %b2b, %n0, %n1, %s, %m, %ob1, %ob2, %ta, %tb;");
    t.line(".reg .b32 %i1a, %i1b, %oi1, %idx;");
    for (reg, param) in [
        ("x", "x_ptr"),
        ("ids", "ids_ptr"),
        ("cent", "cent_ptr"),
        ("norm", "norm_ptr"),
        ("oa", "out_a"),
        ("ob", "out_b"),
        ("oc", "out_c"),
    ] {
        t.line(format!("ld.param.u64 %{reg}, [{param}];"));
        t.line(format!("cvta.to.global.u64 %{reg}, %{reg};"));
    }
    t.line("ld.param.u32 %batch, [batch];");
    t.line("ld.param.u32 %kpad, [k_pad];");
    t.line("mov.u32 %t, %tid.x;");
    t.line("and.b32 %lane, %t, 31;");
    t.line("shr.u32 %warp, %t, 5;");
    t.line("shr.u32 %g, %lane, 2;");
    t.line("and.b32 %tq, %lane, 3;");
    t.line("mov.u32 %tmp, %ctaid.x;");
    t.line(format!("mul.lo.u32 %r0, %tmp, {BLOCK_ROWS};"));
    t.line("shr.u32 %ntiles, %kpad, 6;");
    t.line(format!("mul.lo.u32 %total, %ntiles, {kc_total};"));
    t.line("mov.u32 %sbase, smem;");
    t.line(format!("and.b32 %partc, %t, {};", parts - 1));
    t.line(format!("shr.u32 %rowbase, %t, {};", parts.trailing_zeros()));
    t.line("sub.u32 %tmp3, %batch, 1;");
    for i in 0..chunks {
        t.line(format!(
            "add.u32 %row{i}, %rowbase, {};",
            i * THREADS / parts
        ));
        t.line(format!("add.u32 %tmp, %r0, %row{i};"));
        t.line("min.u32 %tmp, %tmp, %tmp3;");
        t.line("mul.wide.u32 %rd0, %tmp, 4;");
        t.line("add.s64 %rd0, %ids, %rd0;");
        t.line(format!("ld.global.u32 %id{i}, [%rd0];"));
        t.line(format!("mul.wide.u32 %xa{i}, %id{i}, {};", d_pad * 2));
        t.line(format!("add.s64 %xa{i}, %x, %xa{i};"));
    }
    for c in 0..32 {
        t.line(format!("mov.f32 %c{c}, 0f00000000;"));
    }
    if epilogue == Epilogue::Top2 {
        for r in ["b1a", "b2a", "b1b", "b2b"] {
            t.line(format!("mov.f32 %{r}, 0f7F800000;"));
        }
        t.line("mov.u32 %i1a, 0;");
        t.line("mov.u32 %i1b, 0;");
    }
    t.line("mov.u32 %it, 0;");
    t.line("mov.u32 %kc, 0;");
    t.line("mov.u32 %nt, 0;");
    t.line("mov.u32 %stage, 0;");
    if asynchronous {
        t.line("mov.u32 %ikc, 0;");
        t.line("mov.u32 %int, 0;");
        t.line("mov.u32 %istage, 0;");
        for i in 0..stages - 1 {
            t.line(format!("setp.lt.u32 %p2, {i}, %total;"));
            t.line(format!("@!%p2 bra PRO{i};"));
            issue(&mut t, loads, d_pad, "istage", "ikc", "int");
            advance(&mut t, kc_total, stages);
            t.label(&format!("PRO{i}"));
            t.line("cp.async.commit_group;");
        }
    }
    t.label("LOOP");
    t.line("setp.ge.u32 %p1, %it, %total;");
    t.line("@%p1 bra DONE;");
    if asynchronous {
        t.line(format!("add.u32 %tmp, %it, {};", stages - 1));
        t.line("setp.lt.u32 %p2, %tmp, %total;");
        t.line("@!%p2 bra NOISSUE;");
        issue(&mut t, loads, d_pad, "istage", "ikc", "int");
        advance(&mut t, kc_total, stages);
        t.label("NOISSUE");
        t.line("cp.async.commit_group;");
        t.line(format!("cp.async.wait_group {};", stages - 1));
    } else {
        issue(&mut t, loads, d_pad, "stage", "kc", "nt");
    }
    t.line("bar.sync 0;");
    compute(&mut t, loads);
    t.line(format!("setp.eq.u32 %p3, %kc, {};", kc_total - 1));
    t.line("@!%p3 bra NOTILE;");
    epilogue_tile(&mut t, epilogue);
    for c in 0..32 {
        t.line(format!("mov.f32 %c{c}, 0f00000000;"));
    }
    t.line("mov.u32 %kc, 0;");
    t.line("add.u32 %nt, %nt, 1;");
    t.line("bra TILEDONE;");
    t.label("NOTILE");
    t.line("add.u32 %kc, %kc, 1;");
    t.label("TILEDONE");
    t.line("bar.sync 0;");
    if stages > 1 {
        t.line("add.u32 %stage, %stage, 1;");
        t.line(format!("setp.eq.u32 %p4, %stage, {stages};"));
        t.line("@%p4 mov.u32 %stage, 0;");
    }
    t.line("add.u32 %it, %it, 1;");
    t.line("bra LOOP;");
    t.label("DONE");
    if epilogue == Epilogue::Top2 {
        finish_top2(&mut t);
    }
    t.line("ret;");
    t.0.push_str("}\n");
    t.0
}

fn advance(t: &mut Text, kc_total: usize, stages: usize) {
    t.line("add.u32 %ikc, %ikc, 1;");
    t.line(format!("setp.eq.u32 %p4, %ikc, {kc_total};"));
    t.line("@%p4 mov.u32 %ikc, 0;");
    t.line("@%p4 add.u32 %int, %int, 1;");
    t.line("add.u32 %istage, %istage, 1;");
    t.line(format!("setp.eq.u32 %p4, %istage, {stages};"));
    t.line("@%p4 mov.u32 %istage, 0;");
}

/// Copies the A and B chunks of one (k-chunk, centroid-tile) pair into the stage.
fn issue(t: &mut Text, loads: Loads, d_pad: usize, stage: &str, kc: &str, nt: &str) {
    let bk = loads.block_k();
    let parts = bk / 8;
    let chunks = BLOCK_ROWS * parts / THREADS;
    let (stride, tile) = (loads.stride_bytes(), loads.tile_bytes());
    t.line(format!("mul.lo.u32 %koff, %{kc}, {};", bk * 2));
    t.line("shl.b32 %tmp, %partc, 4;");
    t.line("add.u32 %koff, %koff, %tmp;");
    t.line(format!("mul.lo.u32 %tmp2, %{stage}, {};", 2 * tile));
    t.line("add.u32 %tmp2, %tmp2, %sbase;");
    for i in 0..chunks {
        t.line(format!("mad.lo.u32 %sa, %row{i}, {stride}, %tmp2;"));
        t.line("add.u32 %sa, %sa, %tmp;");
        t.line(format!("add.u32 %sb, %sa, {tile};"));
        t.line("cvt.u64.u32 %rd1, %koff;");
        t.line(format!("add.s64 %rd1, %xa{i}, %rd1;"));
        t.line(format!(
            "mad.lo.u32 %addr, %{nt}, {BLOCK_CENTROIDS}, %row{i};"
        ));
        t.line(format!("mul.wide.u32 %rd2, %addr, {};", d_pad * 2));
        t.line("add.s64 %rd2, %cent, %rd2;");
        t.line("cvt.u64.u32 %rd3, %koff;");
        t.line("add.s64 %rd2, %rd2, %rd3;");
        if loads.asynchronous() {
            t.line("cp.async.cg.shared.global [%sa], [%rd1], 16;");
            t.line("cp.async.cg.shared.global [%sb], [%rd2], 16;");
        } else {
            t.line("ld.global.v4.u32 {%l0, %l1, %l2, %l3}, [%rd1];");
            t.line("st.shared.v4.u32 [%sa], {%l0, %l1, %l2, %l3};");
            t.line("ld.global.v4.u32 {%l0, %l1, %l2, %l3}, [%rd2];");
            t.line("st.shared.v4.u32 [%sb], {%l0, %l1, %l2, %l3};");
        }
    }
}

fn compute(t: &mut Text, loads: Loads) {
    let (stride, tile) = (loads.stride_bytes(), loads.tile_bytes());
    t.line(format!("mul.lo.u32 %tmp, %stage, {};", 2 * tile));
    t.line("add.u32 %tmp, %tmp, %sbase;");
    for kstep in 0..loads.block_k() / 16 {
        t.line("shr.u32 %tmp2, %lane, 3;");
        t.line("and.b32 %tmp2, %tmp2, 1;");
        t.line("and.b32 %tmp3, %lane, 7;");
        t.line("mad.lo.u32 %tmp2, %tmp2, 8, %tmp3;");
        t.line("mad.lo.u32 %tmp2, %warp, 16, %tmp2;");
        t.line(format!("mul.lo.u32 %addr, %tmp2, {stride};"));
        t.line("shr.u32 %tmp2, %lane, 4;");
        t.line("and.b32 %tmp2, %tmp2, 1;");
        t.line(format!("mad.lo.u32 %tmp2, %tmp2, 16, {};", kstep * 32));
        t.line("add.u32 %addr, %addr, %tmp2;");
        t.line("add.u32 %addr, %addr, %tmp;");
        t.line("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0, %a1, %a2, %a3}, [%addr];");
        for pair in 0..4 {
            t.line("shr.u32 %tmp2, %lane, 4;");
            t.line("and.b32 %tmp2, %tmp2, 1;");
            t.line("and.b32 %tmp3, %lane, 7;");
            t.line(format!("mad.lo.u32 %tmp2, %tmp2, 8, {};", pair * 16));
            t.line("add.u32 %tmp2, %tmp2, %tmp3;");
            t.line(format!("mul.lo.u32 %addr, %tmp2, {stride};"));
            t.line("shr.u32 %tmp2, %lane, 3;");
            t.line("and.b32 %tmp2, %tmp2, 1;");
            t.line(format!("mad.lo.u32 %tmp2, %tmp2, 16, {};", kstep * 32));
            t.line("add.u32 %addr, %addr, %tmp2;");
            t.line("add.u32 %addr, %addr, %tmp;");
            t.line(format!("add.u32 %addr, %addr, {tile};"));
            t.line("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b0, %b1, %b2, %b3}, [%addr];");
            for (half, (b_lo, b_hi)) in [("%b0", "%b1"), ("%b2", "%b3")].into_iter().enumerate() {
                let j = pair * 2 + half;
                t.line(format!(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%c{}, %c{}, %c{}, %c{}}}, {{%a0, %a1, %a2, %a3}}, {{{b_lo}, {b_hi}}}, {{%c{}, %c{}, %c{}, %c{}}};",
                    4 * j,
                    4 * j + 1,
                    4 * j + 2,
                    4 * j + 3,
                    4 * j,
                    4 * j + 1,
                    4 * j + 2,
                    4 * j + 3
                ));
            }
        }
    }
}

fn insert(t: &mut Text, best: &str, index: &str, second: &str, score: &str, candidate: &str) {
    t.line(format!("setp.lt.f32 %p5, %{score}, %{best};"));
    t.line(format!("min.f32 %m, %{second}, %{score};"));
    t.line(format!("selp.f32 %{second}, %{best}, %m, %p5;"));
    t.line(format!("selp.f32 %{best}, %{score}, %{best}, %p5;"));
    t.line(format!("selp.b32 %{index}, %{candidate}, %{index}, %p5;"));
}

fn epilogue_tile(t: &mut Text, epilogue: Epilogue) {
    t.line("mad.lo.u32 %grow, %warp, 16, %r0;");
    t.line("add.u32 %grow, %grow, %g;");
    t.line("mul.lo.u32 %col, %nt, 64;");
    t.line("mad.lo.u32 %col, %tq, 2, %col;");
    for j in 0..8 {
        t.line(format!("add.u32 %idx, %col, {};", j * 8));
        if epilogue == Epilogue::Dots {
            for (half, rows) in [(0, "%grow"), (2, "%tmp3")] {
                if half == 2 {
                    t.line("add.u32 %tmp3, %grow, 8;");
                }
                t.line(format!("mad.lo.u32 %tmp2, {rows}, %kpad, %idx;"));
                t.line("mul.wide.u32 %rd1, %tmp2, 4;");
                t.line("add.s64 %rd1, %oa, %rd1;");
                t.line(format!(
                    "st.global.v2.f32 [%rd1], {{%c{}, %c{}}};",
                    4 * j + half,
                    4 * j + half + 1
                ));
            }
        } else {
            t.line("mul.wide.u32 %rd1, %idx, 4;");
            t.line("add.s64 %rd1, %norm, %rd1;");
            t.line("ld.global.v2.f32 {%n0, %n1}, [%rd1];");
            t.line("add.u32 %tmp3, %idx, 1;");
            for (cidx, (best, index, second, norm, cand)) in [
                (4 * j, ("b1a", "i1a", "b2a", "n0", "idx")),
                (4 * j + 1, ("b1a", "i1a", "b2a", "n1", "tmp3")),
                (4 * j + 2, ("b1b", "i1b", "b2b", "n0", "idx")),
                (4 * j + 3, ("b1b", "i1b", "b2b", "n1", "tmp3")),
            ] {
                t.line(format!("fma.rn.f32 %s, %c{cidx}, 0fC0000000, %{norm};"));
                insert(t, best, index, second, "s", cand);
            }
        }
    }
}

fn finish_top2(t: &mut Text) {
    for xor in [1, 2] {
        for (best, index, second) in [("b1a", "i1a", "b2a"), ("b1b", "i1b", "b2b")] {
            t.line(format!(
                "shfl.sync.bfly.b32 %ob1, %{best}, {xor}, 31, 0xffffffff;"
            ));
            t.line(format!(
                "shfl.sync.bfly.b32 %ob2, %{second}, {xor}, 31, 0xffffffff;"
            ));
            t.line(format!(
                "shfl.sync.bfly.b32 %oi1, %{index}, {xor}, 31, 0xffffffff;"
            ));
            t.line(format!("setp.lt.f32 %p6, %ob1, %{best};"));
            t.line(format!("setp.eq.f32 %p7, %ob1, %{best};"));
            t.line(format!("setp.lt.u32 %p8, %oi1, %{index};"));
            t.line("and.pred %p7, %p7, %p8;");
            t.line("or.pred %p6, %p6, %p7;");
            t.line(format!("min.f32 %ta, %ob2, %{best};"));
            t.line(format!("min.f32 %tb, %{second}, %ob1;"));
            t.line(format!("selp.f32 %{second}, %ta, %tb, %p6;"));
            t.line(format!("selp.f32 %{best}, %ob1, %{best}, %p6;"));
            t.line(format!("selp.b32 %{index}, %oi1, %{index}, %p6;"));
        }
    }
    t.line("setp.eq.u32 %p9, %tq, 0;");
    t.line("@!%p9 bra END;");
    t.line("mad.lo.u32 %grow, %warp, 16, %r0;");
    t.line("add.u32 %grow, %grow, %g;");
    for (row_offset, best, index, second) in [(0, "b1a", "i1a", "b2a"), (8, "b1b", "i1b", "b2b")] {
        t.line(format!("add.u32 %tmp, %grow, {row_offset};"));
        t.line("setp.lt.u32 %p10, %tmp, %batch;");
        t.line(format!("@!%p10 bra SKIP{row_offset};"));
        t.line("mul.wide.u32 %rd1, %tmp, 4;");
        t.line("add.s64 %rd2, %oa, %rd1;");
        t.line(format!("st.global.f32 [%rd2], %{best};"));
        t.line("add.s64 %rd2, %ob, %rd1;");
        t.line(format!("st.global.u32 [%rd2], %{index};"));
        t.line("add.s64 %rd2, %oc, %rd1;");
        t.line(format!("sub.f32 %m, %{second}, %{best};"));
        t.line("st.global.f32 [%rd2], %m;");
        t.label(&format!("SKIP{row_offset}"));
    }
    t.label("END");
}

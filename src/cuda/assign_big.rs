//! Large-tile fused assignment: every warp owns a `wm x wn` grid of `m16n8k16` tiles, shared
//! memory is XOR-swizzled instead of padded, `cp.async` runs a multistage ring with one barrier
//! per k chunk, and the warps that share a row merge their top-2 through shared memory.

use super::assign_ptx::{Epilogue, Text};

/// Block and warp tiling of a large-tile variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub warps_m: usize,
    pub warps_n: usize,
    pub wm: usize,
    pub wn: usize,
    pub bk: usize,
    pub stages: usize,
    pub min_blocks: usize,
}

impl Shape {
    pub fn block_rows(self) -> usize {
        self.warps_m * self.wm * 16
    }

    pub fn block_centroids(self) -> usize {
        self.warps_n * self.wn * 8
    }

    pub fn threads(self) -> usize {
        self.warps_m * self.warps_n * 32
    }

    fn row_bytes(self) -> usize {
        self.bk * 2
    }

    fn chunks(self) -> usize {
        self.row_bytes() / 16
    }

    fn a_bytes(self) -> usize {
        self.block_rows() * self.row_bytes()
    }

    fn stage_bytes(self) -> usize {
        (self.block_rows() + self.block_centroids()) * self.row_bytes()
    }

    fn merge_bytes(self) -> usize {
        if self.warps_n == 1 {
            return 0;
        }
        self.warps_n * self.block_rows() * 12
    }

    pub fn shared_bytes(self) -> usize {
        self.stages * self.stage_bytes() + self.merge_bytes()
    }

    fn swizzle_shift(self) -> u32 {
        (128 / self.row_bytes()).trailing_zeros()
    }

    fn rows_per_pass(self) -> usize {
        self.threads() / self.chunks()
    }

    fn a_slots(self) -> usize {
        self.block_rows() / self.rows_per_pass()
    }

    fn b_slots(self) -> usize {
        self.block_centroids() / self.rows_per_pass()
    }

    fn rows_per_thread(self) -> usize {
        self.wm * 2
    }
}

fn param_prologue(t: &mut Text, name: &str, sh: Shape) {
    t.0.push_str(".version 7.0\n.target sm_80\n.address_size 64\n\n");
    t.0.push_str(&format!(
        ".extern .shared .align 128 .b8 smem[];\n\n.visible .entry {name}(\n    .param .u64 x_ptr,\n    .param .u64 ids_ptr,\n    .param .u64 cent_ptr,\n    .param .u64 norm_ptr,\n    .param .u64 out_a,\n    .param .u64 out_b,\n    .param .u64 out_c,\n    .param .u32 batch,\n    .param .u32 k_pad\n)\n.maxntid {}, 1, 1\n.minnctapersm {}\n{{\n",
        sh.threads(),
        sh.min_blocks
    ));
}

fn declarations(t: &mut Text, sh: Shape) {
    t.line(".reg .pred %pLoop, %pIssue, %pWrap, %pLast, %pSkip, %pBetter, %pLess, %pEqual, %pIdx, %pTake, %pFirst, %pLeader, %pWrite, %pRowOk;");
    t.line(".reg .b32 %t, %lane, %warp, %warpm, %warpn, %g, %tq, %l7, %h8, %h16, %r0, %batch, %bpad, %kpad, %kpadm1, %ntiles, %total, %it, %kc, %nt, %stage, %ikc, %int, %istage;");
    t.line(".reg .b32 %tmp, %tmp2, %sbase, %soff, %sdst, %dstoff, %row0, %brow, %koff, %aa, %bb, %phase, %rowg, %col, %idx, %idx1, %mbase;");
    t.line(format!(
        ".reg .b32 %aaddr<{0}>, %baddr<{0}>, %id<{1}>;",
        sh.bk / 16,
        sh.a_slots()
    ));
    t.line(format!(".reg .b32 %fa<{}>, %fb<{}>;", sh.wm * 4, sh.wn * 2));
    t.line(format!(".reg .f32 %c<{}>;", sh.wm * sh.wn * 4));
    let rows = sh.rows_per_thread();
    t.line(format!(
        ".reg .f32 %best<{rows}>, %sec<{rows}>, %ob1, %ob2, %ta, %tb, %n0, %n1, %s, %m, %xv;"
    ));
    t.line(format!(".reg .b32 %bidx<{rows}>, %oi1;"));
    t.line(format!(
        ".reg .b64 %x, %ids, %cent, %norm, %oa, %ob, %oc, %rd0, %rd1, %rd2, %koff64, %cc64, %xa<{}>;",
        sh.a_slots()
    ));
}

fn load_params(t: &mut Text) {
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
}

fn thread_constants(t: &mut Text, sh: Shape, d_pad: usize) {
    let chunks = sh.chunks();
    let swizzle = sh.swizzle_shift();
    t.line("mov.u32 %t, %tid.x;");
    t.line("and.b32 %lane, %t, 31;");
    t.line("shr.u32 %warp, %t, 5;");
    t.line(format!("rem.u32 %warpm, %warp, {};", sh.warps_m));
    t.line(format!("div.u32 %warpn, %warp, {};", sh.warps_m));
    t.line("shr.u32 %g, %lane, 2;");
    t.line("and.b32 %tq, %lane, 3;");
    t.line("and.b32 %l7, %lane, 7;");
    t.line("shr.u32 %h8, %lane, 3;");
    t.line("and.b32 %h8, %h8, 1;");
    t.line("shr.u32 %h16, %lane, 4;");
    t.line("and.b32 %h16, %h16, 1;");
    t.line("mov.u32 %tmp, %ctaid.x;");
    t.line(format!("mul.lo.u32 %r0, %tmp, {};", sh.block_rows()));
    t.line(format!(
        "add.u32 %tmp, %kpad, {};",
        sh.block_centroids() - 1
    ));
    t.line(format!(
        "shr.u32 %ntiles, %tmp, {};",
        sh.block_centroids().trailing_zeros()
    ));
    t.line(format!("mul.lo.u32 %total, %ntiles, {};", d_pad / sh.bk));
    t.line("sub.u32 %kpadm1, %kpad, 1;");
    t.line("add.u32 %bpad, %batch, 63;");
    t.line("and.b32 %bpad, %bpad, 0xFFFFFFC0;");
    t.line("mov.u32 %sbase, smem;");
    t.line(format!("shr.u32 %row0, %t, {};", chunks.trailing_zeros()));
    t.line(format!("and.b32 %tmp, %t, {};", chunks - 1));
    t.line(format!("shr.u32 %phase, %row0, {swizzle};"));
    t.line(format!("and.b32 %phase, %phase, {};", chunks - 1));
    t.line("xor.b32 %tmp, %tmp, %phase;");
    t.line("shl.b32 %tmp, %tmp, 4;");
    t.line(format!(
        "mad.lo.u32 %dstoff, %row0, {}, %tmp;",
        sh.row_bytes()
    ));
    t.line(format!("and.b32 %tmp, %t, {};", chunks - 1));
    t.line("shl.b32 %tmp, %tmp, 4;");
    t.line("cvt.u64.u32 %cc64, %tmp;");
    t.line("sub.u32 %tmp2, %batch, 1;");
    for i in 0..sh.a_slots() {
        t.line(format!("add.u32 %tmp, %row0, {};", i * sh.rows_per_pass()));
        t.line("add.u32 %tmp, %r0, %tmp;");
        t.line("min.u32 %tmp, %tmp, %tmp2;");
        t.line("mul.wide.u32 %rd0, %tmp, 4;");
        t.line("add.s64 %rd0, %ids, %rd0;");
        t.line(format!("ld.global.u32 %id{i}, [%rd0];"));
        t.line(format!("mul.wide.u32 %xa{i}, %id{i}, {};", d_pad * 2));
        t.line(format!("add.s64 %xa{i}, %x, %xa{i};"));
        t.line(format!("add.s64 %xa{i}, %xa{i}, %cc64;"));
    }
    t.line(format!("shr.u32 %phase, %l7, {swizzle};"));
    t.line(format!("and.b32 %phase, %phase, {};", chunks - 1));
    t.line(format!("mul.lo.u32 %tmp2, %warpm, {};", sh.wm * 16));
    t.line("mad.lo.u32 %tmp2, %h8, 8, %tmp2;");
    t.line("add.u32 %tmp2, %tmp2, %l7;");
    t.line(format!("mul.lo.u32 %aa, %tmp2, {};", sh.row_bytes()));
    t.line(format!("mul.lo.u32 %tmp2, %warpn, {};", sh.wn * 8));
    t.line("mad.lo.u32 %tmp2, %h16, 8, %tmp2;");
    t.line("add.u32 %tmp2, %tmp2, %l7;");
    t.line(format!("mul.lo.u32 %bb, %tmp2, {};", sh.row_bytes()));
    t.line(format!("add.u32 %bb, %bb, {};", sh.a_bytes()));
    for ks in 0..sh.bk / 16 {
        t.line(format!("add.u32 %tmp, %h16, {};", ks * 2));
        t.line("xor.b32 %tmp, %tmp, %phase;");
        t.line("shl.b32 %tmp, %tmp, 4;");
        t.line(format!("add.u32 %aaddr{ks}, %aa, %tmp;"));
        t.line(format!("add.u32 %tmp, %h8, {};", ks * 2));
        t.line("xor.b32 %tmp, %tmp, %phase;");
        t.line("shl.b32 %tmp, %tmp, 4;");
        t.line(format!("add.u32 %baddr{ks}, %bb, %tmp;"));
    }
}

fn zero_accumulators(t: &mut Text, sh: Shape) {
    for c in 0..sh.wm * sh.wn * 4 {
        t.line(format!("mov.f32 %c{c}, 0f00000000;"));
    }
}

fn advance(t: &mut Text, sh: Shape, d_pad: usize) {
    t.line("add.u32 %ikc, %ikc, 1;");
    t.line(format!("setp.eq.u32 %pWrap, %ikc, {};", d_pad / sh.bk));
    t.line("@%pWrap mov.u32 %ikc, 0;");
    t.line("@%pWrap add.u32 %int, %int, 1;");
    t.line("add.u32 %istage, %istage, 1;");
    t.line(format!("setp.eq.u32 %pWrap, %istage, {};", sh.stages));
    t.line("@%pWrap mov.u32 %istage, 0;");
}

fn issue(t: &mut Text, sh: Shape, d_pad: usize) {
    let row_bytes = sh.row_bytes();
    t.line(format!("mul.lo.u32 %koff, %ikc, {row_bytes};"));
    t.line("cvt.u64.u32 %koff64, %koff;");
    t.line(format!("mul.lo.u32 %sdst, %istage, {};", sh.stage_bytes()));
    t.line("add.u32 %sdst, %sdst, %sbase;");
    t.line("add.u32 %sdst, %sdst, %dstoff;");
    for i in 0..sh.a_slots() {
        t.line(format!("add.s64 %rd1, %xa{i}, %koff64;"));
        t.line(format!(
            "cp.async.cg.shared.global [%sdst + {}], [%rd1], 16;",
            i * sh.rows_per_pass() * row_bytes
        ));
    }
    t.line(format!(
        "mad.lo.u32 %brow, %int, {}, %row0;",
        sh.block_centroids()
    ));
    for i in 0..sh.b_slots() {
        t.line(format!("add.u32 %tmp, %brow, {};", i * sh.rows_per_pass()));
        t.line("min.u32 %tmp, %tmp, %kpadm1;");
        t.line(format!("mul.wide.u32 %rd2, %tmp, {};", d_pad * 2));
        t.line("add.s64 %rd2, %cent, %rd2;");
        t.line("add.s64 %rd2, %rd2, %cc64;");
        t.line("add.s64 %rd2, %rd2, %koff64;");
        t.line(format!(
            "cp.async.cg.shared.global [%sdst + {}], [%rd2], 16;",
            sh.a_bytes() + i * sh.rows_per_pass() * row_bytes
        ));
    }
}

fn compute(t: &mut Text, sh: Shape) {
    let row_bytes = sh.row_bytes();
    t.line(format!("mul.lo.u32 %soff, %stage, {};", sh.stage_bytes()));
    t.line("add.u32 %soff, %soff, %sbase;");
    for ks in 0..sh.bk / 16 {
        t.line(format!("add.u32 %aa, %aaddr{ks}, %soff;"));
        for mt in 0..sh.wm {
            t.line(format!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%fa{}, %fa{}, %fa{}, %fa{}}}, [%aa + {}];",
                4 * mt,
                4 * mt + 1,
                4 * mt + 2,
                4 * mt + 3,
                mt * 16 * row_bytes
            ));
        }
        t.line(format!("add.u32 %bb, %baddr{ks}, %soff;"));
        for pair in 0..sh.wn / 2 {
            t.line(format!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%fb{}, %fb{}, %fb{}, %fb{}}}, [%bb + {}];",
                4 * pair,
                4 * pair + 1,
                4 * pair + 2,
                4 * pair + 3,
                pair * 16 * row_bytes
            ));
        }
        for mt in 0..sh.wm {
            for j in 0..sh.wn {
                let c = 4 * (mt * sh.wn + j);
                let b = 4 * (j / 2) + 2 * (j % 2);
                t.line(format!(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%c{}, %c{}, %c{}, %c{}}}, {{%fa{}, %fa{}, %fa{}, %fa{}}}, {{%fb{}, %fb{}}}, {{%c{}, %c{}, %c{}, %c{}}};",
                    c, c + 1, c + 2, c + 3,
                    4 * mt, 4 * mt + 1, 4 * mt + 2, 4 * mt + 3,
                    b, b + 1,
                    c, c + 1, c + 2, c + 3
                ));
            }
        }
    }
}

fn insert(t: &mut Text, slot: usize, candidate: &str) {
    t.line(format!("setp.lt.f32 %pBetter, %s, %best{slot};"));
    t.line(format!("min.f32 %m, %sec{slot}, %s;"));
    t.line(format!("selp.f32 %sec{slot}, %best{slot}, %m, %pBetter;"));
    t.line(format!("selp.f32 %best{slot}, %s, %best{slot}, %pBetter;"));
    t.line(format!(
        "selp.b32 %bidx{slot}, %{candidate}, %bidx{slot}, %pBetter;"
    ));
}

fn row_slot(mt: usize, half: usize) -> usize {
    mt * 2 + half
}

fn column_base(t: &mut Text, sh: Shape) {
    t.line(format!("mul.lo.u32 %col, %nt, {};", sh.block_centroids()));
    t.line(format!("mad.lo.u32 %col, %warpn, {}, %col;", sh.wn * 8));
    t.line("mad.lo.u32 %col, %tq, 2, %col;");
}

fn epilogue_tile(t: &mut Text, sh: Shape, epilogue: Epilogue) {
    column_base(t, sh);
    t.line(format!("mad.lo.u32 %rowg, %warpm, {}, %r0;", sh.wm * 16));
    t.line("add.u32 %rowg, %rowg, %g;");
    for j in 0..sh.wn {
        t.line(format!("add.u32 %idx, %col, {};", j * 8));
        if epilogue == Epilogue::Dots {
            for mt in 0..sh.wm {
                for half in 0..2 {
                    let c = 4 * (mt * sh.wn + j) + 2 * half;
                    t.line(format!("add.u32 %tmp, %rowg, {};", mt * 16 + half * 8));
                    t.line("setp.lt.u32 %pRowOk, %tmp, %bpad;");
                    t.line("mad.lo.u32 %tmp2, %tmp, %kpad, %idx;");
                    t.line("mul.wide.u32 %rd1, %tmp2, 4;");
                    t.line("add.s64 %rd1, %oa, %rd1;");
                    t.line(format!(
                        "@%pRowOk st.global.v2.f32 [%rd1], {{%c{c}, %c{}}};",
                        c + 1
                    ));
                }
            }
            continue;
        }
        t.line("mul.wide.u32 %rd1, %idx, 4;");
        t.line("add.s64 %rd1, %norm, %rd1;");
        t.line("ld.global.v2.f32 {%n0, %n1}, [%rd1];");
        t.line("add.u32 %idx1, %idx, 1;");
        for mt in 0..sh.wm {
            for half in 0..2 {
                let slot = row_slot(mt, half);
                let c = 4 * (mt * sh.wn + j) + 2 * half;
                t.line(format!("fma.rn.f32 %s, %c{c}, 0fC0000000, %n0;"));
                insert(t, slot, "idx");
                t.line(format!("fma.rn.f32 %s, %c{}, 0fC0000000, %n1;", c + 1));
                insert(t, slot, "idx1");
            }
        }
    }
}

fn merge_in(t: &mut Text, slot: usize) {
    t.line(format!("setp.lt.f32 %pLess, %ob1, %best{slot};"));
    t.line(format!("setp.eq.f32 %pEqual, %ob1, %best{slot};"));
    t.line(format!("setp.lt.u32 %pIdx, %oi1, %bidx{slot};"));
    t.line("and.pred %pEqual, %pEqual, %pIdx;");
    t.line("or.pred %pTake, %pLess, %pEqual;");
    t.line(format!("min.f32 %ta, %ob2, %best{slot};"));
    t.line(format!("min.f32 %tb, %sec{slot}, %ob1;"));
    t.line(format!("selp.f32 %sec{slot}, %ta, %tb, %pTake;"));
    t.line(format!("selp.f32 %best{slot}, %ob1, %best{slot}, %pTake;"));
    t.line(format!("selp.b32 %bidx{slot}, %oi1, %bidx{slot}, %pTake;"));
}

fn finish_top2(t: &mut Text, sh: Shape) {
    let rows = sh.rows_per_thread();
    for xor in [1, 2] {
        for slot in 0..rows {
            t.line(format!(
                "shfl.sync.bfly.b32 %ob1, %best{slot}, {xor}, 31, 0xffffffff;"
            ));
            t.line(format!(
                "shfl.sync.bfly.b32 %ob2, %sec{slot}, {xor}, 31, 0xffffffff;"
            ));
            t.line(format!(
                "shfl.sync.bfly.b32 %oi1, %bidx{slot}, {xor}, 31, 0xffffffff;"
            ));
            merge_in(t, slot);
        }
    }
    t.line("setp.eq.u32 %pLeader, %tq, 0;");
    if sh.warps_n > 1 {
        let rows_total = sh.block_rows() * 4;
        t.line("mov.u32 %mbase, smem;");
        t.line(format!(
            "add.u32 %mbase, %mbase, {};",
            sh.stages * sh.stage_bytes()
        ));
        t.line("setp.ne.u32 %pFirst, %warpn, 0;");
        t.line("and.pred %pWrite, %pFirst, %pLeader;");
        t.line(format!("mul.lo.u32 %tmp, %warpn, {rows_total};"));
        t.line(format!(
            "mad.lo.u32 %tmp, %warpm, {}, %tmp;",
            sh.wm * 16 * 4
        ));
        t.line("mad.lo.u32 %tmp, %g, 4, %tmp;");
        t.line("add.u32 %mbase, %mbase, %tmp;");
        for slot in 0..rows {
            let (mt, half) = (slot / 2, slot % 2);
            let offset = (mt * 16 + half * 8) * 4;
            t.line(format!(
                "@%pWrite st.shared.f32 [%mbase + {offset}], %best{slot};"
            ));
            t.line(format!(
                "@%pWrite st.shared.f32 [%mbase + {}], %sec{slot};",
                offset + sh.block_rows() * sh.warps_n * 4
            ));
            t.line(format!(
                "@%pWrite st.shared.u32 [%mbase + {}], %bidx{slot};",
                offset + 2 * sh.block_rows() * sh.warps_n * 4
            ));
        }
        t.line("bar.sync 0;");
        t.line("setp.eq.u32 %pFirst, %warpn, 0;");
        t.line("and.pred %pWrite, %pFirst, %pLeader;");
        t.line("mov.u32 %mbase, smem;");
        t.line(format!(
            "add.u32 %mbase, %mbase, {};",
            sh.stages * sh.stage_bytes()
        ));
        t.line(format!("mad.lo.u32 %tmp, %warpm, {}, 0;", sh.wm * 16 * 4));
        t.line("mad.lo.u32 %tmp, %g, 4, %tmp;");
        t.line("add.u32 %mbase, %mbase, %tmp;");
        for other in 1..sh.warps_n {
            for slot in 0..rows {
                let (mt, half) = (slot / 2, slot % 2);
                let offset = other * sh.block_rows() * 4 + (mt * 16 + half * 8) * 4;
                t.line(format!("ld.shared.f32 %ob1, [%mbase + {offset}];"));
                t.line(format!(
                    "ld.shared.f32 %ob2, [%mbase + {}];",
                    offset + sh.block_rows() * sh.warps_n * 4
                ));
                t.line(format!(
                    "ld.shared.u32 %oi1, [%mbase + {}];",
                    offset + 2 * sh.block_rows() * sh.warps_n * 4
                ));
                merge_in(t, slot);
            }
        }
    }
    if sh.warps_n == 1 {
        t.line("mov.pred %pWrite, %pLeader;");
    }
    t.line(format!("mad.lo.u32 %rowg, %warpm, {}, %r0;", sh.wm * 16));
    t.line("add.u32 %rowg, %rowg, %g;");
    for slot in 0..rows {
        let (mt, half) = (slot / 2, slot % 2);
        t.line(format!("add.u32 %tmp, %rowg, {};", mt * 16 + half * 8));
        t.line("setp.lt.u32 %pRowOk, %tmp, %batch;");
        t.line("and.pred %pRowOk, %pRowOk, %pWrite;");
        t.line("mul.wide.u32 %rd1, %tmp, 4;");
        t.line("add.s64 %rd2, %oa, %rd1;");
        t.line(format!("@%pRowOk st.global.f32 [%rd2], %best{slot};"));
        t.line("add.s64 %rd2, %ob, %rd1;");
        t.line(format!("@%pRowOk st.global.u32 [%rd2], %bidx{slot};"));
        t.line("add.s64 %rd2, %oc, %rd1;");
        t.line(format!("sub.f32 %m, %sec{slot}, %best{slot};"));
        t.line("@%pRowOk st.global.f32 [%rd2], %m;");
    }
}

/// Emits the kernel for `d`, parameters as in [`super::assign_ptx::assign`].
pub fn emit(d: usize, epilogue: Epilogue, sh: Shape, name: &str) -> String {
    let d_pad = d.div_ceil(64) * 64;
    let kc_total = d_pad / sh.bk;
    let mut t = Text(String::new());
    param_prologue(&mut t, name, sh);
    declarations(&mut t, sh);
    load_params(&mut t);
    thread_constants(&mut t, sh, d_pad);
    zero_accumulators(&mut t, sh);
    if epilogue == Epilogue::Top2 {
        for slot in 0..sh.rows_per_thread() {
            t.line(format!("mov.f32 %best{slot}, 0f7F800000;"));
            t.line(format!("mov.f32 %sec{slot}, 0f7F800000;"));
            t.line(format!("mov.u32 %bidx{slot}, 0;"));
        }
    }
    for reg in ["it", "kc", "nt", "stage", "ikc", "int", "istage"] {
        t.line(format!("mov.u32 %{reg}, 0;"));
    }
    for i in 0..sh.stages - 1 {
        t.line(format!("setp.lt.u32 %pIssue, {i}, %total;"));
        t.line(format!("@!%pIssue bra PRO{i};"));
        issue(&mut t, sh, d_pad);
        advance(&mut t, sh, d_pad);
        t.label(&format!("PRO{i}"));
        t.line("cp.async.commit_group;");
    }
    t.label("LOOP");
    t.line("setp.ge.u32 %pLoop, %it, %total;");
    t.line("@%pLoop bra DONE;");
    t.line(format!("cp.async.wait_group {};", sh.stages - 2));
    t.line("bar.sync 0;");
    t.line(format!("add.u32 %tmp, %it, {};", sh.stages - 1));
    t.line("setp.lt.u32 %pIssue, %tmp, %total;");
    t.line("@!%pIssue bra NOISSUE;");
    issue(&mut t, sh, d_pad);
    advance(&mut t, sh, d_pad);
    t.label("NOISSUE");
    t.line("cp.async.commit_group;");
    t.line(format!("mul.lo.u32 %tmp, %nt, {};", sh.block_centroids()));
    t.line(format!("mad.lo.u32 %tmp, %warpn, {}, %tmp;", sh.wn * 8));
    t.line("setp.ge.u32 %pSkip, %tmp, %kpad;");
    t.line("@%pSkip bra NOCOMPUTE;");
    compute(&mut t, sh);
    t.label("NOCOMPUTE");
    t.line(format!("setp.eq.u32 %pLast, %kc, {};", kc_total - 1));
    t.line("@!%pLast bra NOTILE;");
    t.line("@%pSkip bra TILEEND;");
    epilogue_tile(&mut t, sh, epilogue);
    zero_accumulators(&mut t, sh);
    t.label("TILEEND");
    t.line("mov.u32 %kc, 0;");
    t.line("add.u32 %nt, %nt, 1;");
    t.line("bra TILEDONE;");
    t.label("NOTILE");
    t.line("add.u32 %kc, %kc, 1;");
    t.label("TILEDONE");
    t.line("add.u32 %stage, %stage, 1;");
    t.line(format!("setp.eq.u32 %pWrap, %stage, {};", sh.stages));
    t.line("@%pWrap mov.u32 %stage, 0;");
    t.line("add.u32 %it, %it, 1;");
    t.line("bra LOOP;");
    t.label("DONE");
    t.line("cp.async.wait_group 0;");
    t.line("bar.sync 0;");
    if epilogue == Epilogue::Top2 {
        finish_top2(&mut t, sh);
    }
    t.line("ret;");
    t.0.push_str("}\n");
    t.0
}

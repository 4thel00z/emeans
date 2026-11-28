//! PTX kernels of the device-resident training step: centroid preparation, objective, EMA update,
//! split application, closing means and the small bookkeeping kernels.

const THREADS: usize = 256;

pub struct Kernel {
    text: String,
}

impl Kernel {
    fn new(name: &str, params: &[(&str, &str)]) -> Kernel {
        let mut text = String::from(".version 7.0\n.target sm_80\n.address_size 64\n\n");
        text.push_str(&format!(".visible .entry {name}(\n"));
        let list: Vec<String> = params
            .iter()
            .map(|(ty, n)| format!("    .param .{ty} {n}"))
            .collect();
        text.push_str(&list.join(",\n"));
        text.push_str("\n)\n{\n");
        let mut k = Kernel { text };
        k.line(".reg .pred %q<48>;");
        k.line(".reg .pred %pc<16>;");
        k.line(".reg .b32 %r<48>;");
        k.line(".reg .b64 %d<32>;");
        k.line(".reg .f32 %f<64>;");
        k.line(".reg .f64 %e<8>;");
        k.line(".reg .b16 %h<2>;");
        k.line(".shared .align 4 .b32 sh_red[8];");
        k
    }

    fn line(&mut self, text: impl AsRef<str>) {
        self.text.push_str("    ");
        self.text.push_str(text.as_ref());
        self.text.push('\n');
    }

    fn label(&mut self, name: &str) {
        self.text.push_str(name);
        self.text.push_str(":\n");
    }

    fn finish(mut self) -> String {
        self.text.push_str("}\n");
        self.text
    }

    /// `%d{reg}` <- the global address of kernel parameter `param`.
    fn param_ptr(&mut self, reg: usize, param: &str) {
        self.line(format!("ld.param.u64 %d{reg}, [{param}];"));
        self.line(format!("cvta.to.global.u64 %d{reg}, %d{reg};"));
    }

    fn param_u32(&mut self, reg: usize, param: &str) {
        self.line(format!("ld.param.u32 %r{reg}, [{param}];"));
    }

    /// %r0 = tid.x, %r1 = lane, %r2 = warp, %r3 = ctaid.x.
    fn ids(&mut self) {
        self.line("mov.u32 %r0, %tid.x;");
        self.line("and.b32 %r1, %r0, 31;");
        self.line("shr.u32 %r2, %r0, 5;");
        self.line("mov.u32 %r3, %ctaid.x;");
    }

    /// Sum of f32 register `%f{value}` across the 256 threads, left in `%f{out}` on every thread.
    /// Uses %r4..%r5, %f60, %f61, %q15.
    fn block_sum(&mut self, value: usize, out: usize) {
        self.line(format!("mov.f32 %f60, %f{value};"));
        for delta in [16, 8, 4, 2, 1] {
            self.line(format!(
                "shfl.sync.bfly.b32 %f61, %f60, {delta}, 31, 0xffffffff;"
            ));
            self.line("add.f32 %f60, %f60, %f61;");
        }
        self.line("mov.u32 %r4, sh_red;");
        self.line("shl.b32 %r5, %r2, 2;");
        self.line("add.u32 %r5, %r4, %r5;");
        self.line("setp.eq.u32 %q15, %r1, 0;");
        self.line("@%q15 st.shared.f32 [%r5], %f60;");
        self.line("bar.sync 0;");
        self.line(format!("ld.shared.f32 %f{out}, [sh_red];"));
        for w in 1..8 {
            self.line(format!("ld.shared.f32 %f61, [sh_red+{}];", w * 4));
            self.line(format!("add.f32 %f{out}, %f{out}, %f61;"));
        }
        self.line("bar.sync 0;");
    }

    /// %pc{c} = (tid + 256 c < limit).
    fn column_predicates(&mut self, cols: usize, limit: usize) {
        for c in 0..cols {
            self.line(format!("add.u32 %r6, %r0, {};", THREADS * c));
            self.line(format!("setp.lt.u32 %pc{c}, %r6, {limit};"));
        }
    }
}

pub fn prep_name(d: usize, spherical: bool) -> String {
    format!("prep_centroids_d{d}_s{}", u8::from(spherical))
}

/// One block per padded centroid row. Writes the bf16 copy (zero padded), the norms of the rounded
/// values (0 for spherical, +inf on padding rows) and, for spherical, the unit readout in f32.
/// Params: cent f32 `[k,d]`, readout f32 `[k,d]`, bf16 `[k_pad, d_pad]`, norms f32 `[k_pad]`, k.
pub fn prep_centroids(d: usize, spherical: bool, d_pad: usize) -> String {
    let cols = d_pad.div_ceil(THREADS);
    let mut k = Kernel::new(
        &prep_name(d, spherical),
        &[
            ("u64", "cent_ptr"),
            ("u64", "ro_ptr"),
            ("u64", "bf_ptr"),
            ("u64", "norm_ptr"),
            ("u32", "k"),
        ],
    );
    k.param_ptr(0, "cent_ptr");
    k.param_ptr(1, "ro_ptr");
    k.param_ptr(2, "bf_ptr");
    k.param_ptr(3, "norm_ptr");
    k.param_u32(7, "k");
    k.ids();
    k.column_predicates(cols, d);
    k.line(format!("mul.wide.u32 %d4, %r3, {};", d_pad * 2));
    k.line("add.s64 %d4, %d2, %d4;");
    k.line("setp.ge.u32 %q14, %r3, %r7;");
    k.line("@%q14 bra PADROW;");
    k.line(format!("mul.wide.u32 %d5, %r3, {};", d * 4));
    k.line("cvt.u64.u32 %d26, %r0;");
    k.line("shl.b64 %d26, %d26, 2;");
    k.line("add.s64 %d5, %d5, %d26;");
    k.line("add.s64 %d6, %d0, %d5;");
    k.line("add.s64 %d7, %d1, %d5;");
    k.line("mov.f32 %f40, 0f3F800000;");
    if spherical {
        k.line("mov.f32 %f41, 0f00000000;");
        for c in 0..cols {
            k.line(format!("mov.f32 %f{c}, 0f00000000;"));
            k.line(format!(
                "@%pc{c} ld.global.f32 %f{c}, [%d6+{}];",
                THREADS * c * 4
            ));
            k.line(format!("fma.rn.f32 %f41, %f{c}, %f{c}, %f41;"));
        }
        k.block_sum(41, 42);
        k.line("sqrt.rn.f32 %f42, %f42;");
        k.line("setp.gt.f32 %q13, %f42, 0f00000000;");
        k.line("div.rn.f32 %f43, 0f3F800000, %f42;");
        k.line("selp.f32 %f40, %f43, 0f00000000, %q13;");
    }
    k.line("mov.f32 %f44, 0f00000000;");
    k.line("mov.b16 %h1, 0;");
    for c in 0..cols {
        let col = THREADS * c;
        k.line(format!("mov.f32 %f{c}, 0f00000000;"));
        k.line(format!("@%pc{c} ld.global.f32 %f{c}, [%d6+{}];", col * 4));
        k.line(format!("mul.f32 %f{c}, %f{c}, %f40;"));
        if spherical {
            k.line(format!("@%pc{c} st.global.f32 [%d7+{}], %f{c};", col * 4));
        }
        k.line(format!("cvt.rn.bf16.f32 %h0, %f{c};"));
        k.line("mov.b32 %r8, {%h1, %h0};");
        k.line(format!("mov.b32 %f{}, %r8;", 20 + c));
        k.line(format!(
            "fma.rn.f32 %f44, %f{}, %f{}, %f44;",
            20 + c,
            20 + c
        ));
        k.line(format!("add.u32 %r6, %r0, {col};"));
        k.line(format!("setp.lt.u32 %q12, %r6, {d_pad};"));
        k.line("mul.wide.u32 %d8, %r6, 2;");
        k.line("add.s64 %d8, %d4, %d8;");
        k.line("@%q12 st.global.b16 [%d8], %h0;");
    }
    k.block_sum(44, 45);
    k.line("setp.eq.u32 %q11, %r0, 0;");
    if spherical {
        k.line("mov.f32 %f45, 0f00000000;");
    }
    k.line("mul.wide.u32 %d9, %r3, 4;");
    k.line("add.s64 %d9, %d3, %d9;");
    k.line("@%q11 st.global.f32 [%d9], %f45;");
    k.line("bra FIN;");
    k.label("PADROW");
    for c in 0..cols {
        k.line(format!("add.u32 %r6, %r0, {};", THREADS * c));
        k.line(format!("setp.lt.u32 %q12, %r6, {d_pad};"));
        k.line("mul.wide.u32 %d8, %r6, 2;");
        k.line("add.s64 %d8, %d4, %d8;");
        k.line("mov.b16 %h0, 0;");
        k.line("@%q12 st.global.b16 [%d8], %h0;");
    }
    k.line("setp.eq.u32 %q11, %r0, 0;");
    k.line("mul.wide.u32 %d9, %r3, 4;");
    k.line("add.s64 %d9, %d3, %d9;");
    k.line("mov.f32 %f45, 0f7F800000;");
    k.line("@%q11 st.global.f32 [%d9], %f45;");
    k.label("FIN");
    k.line("ret;");
    k.finish()
}

pub fn objective_name(spherical: bool) -> String {
    format!("objective_s{}", u8::from(spherical))
}

/// Single block of 1024 threads: adds the batch objective into an f64 accumulator in a fixed order
/// and, when `flags[1]` is set, records `label + 1` at each row's id.
/// Params: best f32 `[B]`, label u32 `[B]`, ids u32 `[B]`, xnorm f32 `[n]`, labels_out u32 `[n]`, obj f64 `[1]`,
/// flags u32 `[2]`, batch.
pub fn objective(spherical: bool) -> String {
    let mut k = Kernel::new(
        &objective_name(spherical),
        &[
            ("u64", "best_ptr"),
            ("u64", "label_ptr"),
            ("u64", "ids_ptr"),
            ("u64", "xnorm_ptr"),
            ("u64", "labels_out_ptr"),
            ("u64", "obj_ptr"),
            ("u64", "flags_ptr"),
            ("u32", "batch"),
        ],
    );
    for (i, p) in [
        "best_ptr",
        "label_ptr",
        "ids_ptr",
        "xnorm_ptr",
        "labels_out_ptr",
        "obj_ptr",
        "flags_ptr",
    ]
    .iter()
    .enumerate()
    {
        k.param_ptr(i, p);
    }
    k.param_u32(7, "batch");
    k.line(".shared .align 8 .b8 sh_f64[8192];");
    k.line("mov.u32 %r0, %tid.x;");
    k.line("ld.global.u32 %r9, [%d6+4];");
    k.line("setp.ne.u32 %q1, %r9, 0;");
    k.line("mov.f64 %e0, 0d0000000000000000;");
    k.line("mov.u32 %r8, %r0;");
    k.label("LOOP");
    k.line("setp.ge.u32 %q0, %r8, %r7;");
    k.line("@%q0 bra DONE;");
    k.line("mul.wide.u32 %d8, %r8, 4;");
    k.line("add.s64 %d9, %d2, %d8;");
    k.line("ld.global.u32 %r10, [%d9];");
    k.line("add.s64 %d9, %d0, %d8;");
    k.line("ld.global.f32 %f0, [%d9];");
    if spherical {
        k.line("add.f32 %f1, %f0, 0f40000000;");
    } else {
        k.line("mul.wide.u32 %d10, %r10, 4;");
        k.line("add.s64 %d10, %d3, %d10;");
        k.line("ld.global.f32 %f2, [%d10];");
        k.line("add.f32 %f1, %f0, %f2;");
        k.line("max.f32 %f1, %f1, 0f00000000;");
    }
    k.line("cvt.f64.f32 %e1, %f1;");
    k.line("add.f64 %e0, %e0, %e1;");
    k.line("@!%q1 bra NOCAP;");
    k.line("add.s64 %d9, %d1, %d8;");
    k.line("ld.global.u32 %r11, [%d9];");
    k.line("add.u32 %r11, %r11, 1;");
    k.line("mul.wide.u32 %d10, %r10, 4;");
    k.line("add.s64 %d10, %d4, %d10;");
    k.line("st.global.u32 [%d10], %r11;");
    k.label("NOCAP");
    k.line("add.u32 %r8, %r8, 1024;");
    k.line("bra LOOP;");
    k.label("DONE");
    k.line("mov.u32 %r12, sh_f64;");
    k.line("shl.b32 %r13, %r0, 3;");
    k.line("add.u32 %r13, %r12, %r13;");
    k.line("st.shared.f64 [%r13], %e0;");
    k.line("bar.sync 0;");
    k.line("mov.u32 %r14, 512;");
    k.label("TREE");
    k.line("setp.ge.u32 %q2, %r0, %r14;");
    k.line("@%q2 bra SKIP;");
    k.line("shl.b32 %r15, %r14, 3;");
    k.line("add.u32 %r15, %r13, %r15;");
    k.line("ld.shared.f64 %e2, [%r15];");
    k.line("ld.shared.f64 %e3, [%r13];");
    k.line("add.f64 %e3, %e3, %e2;");
    k.line("st.shared.f64 [%r13], %e3;");
    k.label("SKIP");
    k.line("bar.sync 0;");
    k.line("shr.u32 %r14, %r14, 1;");
    k.line("setp.gt.u32 %q3, %r14, 0;");
    k.line("@%q3 bra TREE;");
    k.line("setp.eq.u32 %q4, %r0, 0;");
    k.line("@!%q4 bra FIN;");
    k.line("ld.shared.f64 %e4, [sh_f64];");
    k.line("ld.global.f64 %e5, [%d5];");
    k.line("add.f64 %e5, %e5, %e4;");
    k.line("st.global.f64 [%d5], %e5;");
    k.label("FIN");
    k.line("ret;");
    k.finish()
}

/// Copies `perm[counters[1] * stride ..][..batch]` into `ids`. Params: perm, ids, counters, stride, batch.
pub fn gather_ids() -> String {
    let mut k = Kernel::new(
        "gather_ids",
        &[
            ("u64", "perm_ptr"),
            ("u64", "ids_ptr"),
            ("u64", "counters_ptr"),
            ("u32", "stride"),
            ("u32", "batch"),
        ],
    );
    k.param_ptr(0, "perm_ptr");
    k.param_ptr(1, "ids_ptr");
    k.param_ptr(2, "counters_ptr");
    k.param_u32(7, "stride");
    k.param_u32(8, "batch");
    k.line("mov.u32 %r0, %tid.x;");
    k.line("mov.u32 %r3, %ctaid.x;");
    k.line("mov.u32 %r4, %ntid.x;");
    k.line("mad.lo.u32 %r5, %r3, %r4, %r0;");
    k.line("setp.ge.u32 %q0, %r5, %r8;");
    k.line("@%q0 bra FIN;");
    k.line("ld.global.u32 %r9, [%d2+4];");
    k.line("mad.lo.u32 %r10, %r9, %r7, %r5;");
    k.line("mul.wide.u32 %d3, %r10, 4;");
    k.line("add.s64 %d3, %d0, %d3;");
    k.line("ld.global.u32 %r11, [%d3];");
    k.line("mul.wide.u32 %d4, %r5, 4;");
    k.line("add.s64 %d4, %d1, %d4;");
    k.line("st.global.u32 [%d4], %r11;");
    k.label("FIN");
    k.line("ret;");
    k.finish()
}

/// Increments the global step and the epoch step. Params: counters.
pub fn advance() -> String {
    let mut k = Kernel::new("advance_step", &[("u64", "counters_ptr")]);
    k.param_ptr(0, "counters_ptr");
    k.line("ld.global.u32 %r0, [%d0];");
    k.line("add.u32 %r0, %r0, 1;");
    k.line("st.global.u32 [%d0], %r0;");
    k.line("ld.global.u32 %r1, [%d0+4];");
    k.line("add.u32 %r1, %r1, 1;");
    k.line("st.global.u32 [%d0+4], %r1;");
    k.line("ret;");
    k.finish()
}

pub fn update_name(d: usize, removal: bool) -> String {
    format!("update_d{d}_r{}", u8::from(removal))
}

/// Largest dimension the PTX training path supports (register layout of the per-thread columns).
pub const MAX_D: usize = 2048;

/// EMA update of one cluster per block (see the Burn path: mass, position, removal statistics, axes,
/// last-pass sums). Params: stats `[k,W]`, cent, usage, ustat, rcost, axes, axis_norm, pass_sums,
/// pass_counts, rates `[steps * 2]`, counters, flags.
pub fn update(d: usize, removal: bool) -> String {
    let cols = d.div_ceil(THREADS);
    let width = if removal { 2 * d + 2 } else { d + 1 };
    let names = [
        "stats_ptr",
        "cent_ptr",
        "usage_ptr",
        "ustat_ptr",
        "rcost_ptr",
        "axes_ptr",
        "axnorm_ptr",
        "psum_ptr",
        "pcount_ptr",
        "rates_ptr",
        "counters_ptr",
        "flags_ptr",
    ];
    let params: Vec<(&str, &str)> = names.iter().map(|n| ("u64", *n)).collect();
    let mut k = Kernel::new(&update_name(d, removal), &params);
    for (i, p) in names.iter().enumerate() {
        k.param_ptr(i, p);
    }
    k.ids();
    k.column_predicates(cols, d);
    k.line("ld.global.u32 %r7, [%d10];");
    k.line("mul.wide.u32 %d12, %r7, 8;");
    k.line("add.s64 %d12, %d9, %d12;");
    k.line("ld.global.f32 %f0, [%d12];");
    k.line("ld.global.f32 %f1, [%d12+4];");
    k.line("ld.global.u32 %r8, [%d11];");
    k.line("setp.ne.u32 %q1, %r8, 0;");
    k.line(format!("mul.wide.u32 %d13, %r3, {};", width * 4));
    k.line("add.s64 %d13, %d0, %d13;");
    k.line(format!("ld.global.f32 %f2, [%d13+{}];", d * 4));
    k.line("mul.wide.u32 %d14, %r3, 4;");
    k.line("add.s64 %d15, %d2, %d14;");
    k.line("ld.global.f32 %f3, [%d15];");
    k.line("mul.f32 %f4, %f3, %f1;");
    k.line("fma.rn.f32 %f5, %f0, %f2, %f4;");
    k.line("setp.gt.f32 %q2, %f2, 0f00000000;");
    k.line("mul.f32 %f6, %f0, %f2;");
    k.line("div.rn.f32 %f7, %f6, %f5;");
    k.line("selp.f32 %f7, %f7, 0f00000000, %q2;");
    k.line("div.rn.f32 %f8, 0f3F800000, %f2;");
    k.line("selp.f32 %f8, %f8, 0f00000000, %q2;");
    k.line("selp.f32 %f9, %f5, %f4, %q2;");
    k.line("setp.eq.u32 %q3, %r0, 0;");
    k.line("@%q3 st.global.f32 [%d15], %f9;");
    k.line("and.pred %q5, %q3, %q1;");
    k.line("add.s64 %d16, %d8, %d14;");
    k.line("@%q5 ld.global.f32 %f52, [%d16];");
    k.line("@%q5 add.f32 %f52, %f52, %f2;");
    k.line("@%q5 st.global.f32 [%d16], %f52;");
    k.line(format!("mul.wide.u32 %d17, %r3, {};", d * 4));
    k.line("cvt.u64.u32 %d26, %r0;");
    k.line("shl.b64 %d26, %d26, 2;");
    k.line("add.s64 %d17, %d17, %d26;");
    k.line("add.s64 %d18, %d1, %d17;");
    k.line("add.s64 %d19, %d7, %d17;");
    k.line("add.s64 %d28, %d13, %d26;");
    if removal {
        k.line("add.s64 %d20, %d3, %d17;");
        k.line("add.s64 %d21, %d5, %d17;");
        k.line("mov.f32 %f40, 0f00000000;");
    }
    for c in 0..cols {
        let col = THREADS * c * 4;
        let (sum, cen, tmp) = (10 + c, 20 + c, 30 + c);
        k.line(format!("and.pred %q{}, %pc{c}, %q1;", 20 + c));
        k.line(format!("mov.f32 %f{sum}, 0f00000000;"));
        k.line(format!("@%pc{c} ld.global.f32 %f{sum}, [%d28+{col}];"));
        k.line(format!("mov.f32 %f{cen}, 0f00000000;"));
        k.line(format!("@%pc{c} ld.global.f32 %f{cen}, [%d18+{col}];"));
        k.line(format!("mul.f32 %f{tmp}, %f{sum}, %f8;"));
        k.line(format!("sub.f32 %f{tmp}, %f{tmp}, %f{cen};"));
        k.line(format!("fma.rn.f32 %f{cen}, %f{tmp}, %f7, %f{cen};"));
        k.line(format!("@%pc{c} st.global.f32 [%d18+{col}], %f{cen};"));
        k.line(format!("@%q{} ld.global.f32 %f50, [%d19+{col}];", 20 + c));
        k.line(format!("@%q{} add.f32 %f50, %f50, %f{sum};", 20 + c));
        k.line(format!("@%q{} st.global.f32 [%d19+{col}], %f50;", 20 + c));
        if removal {
            k.line(format!("mov.f32 %f{tmp}, 0f00000000;"));
            k.line(format!("@%pc{c} ld.global.f32 %f{tmp}, [%d20+{col}];"));
            k.line("mov.f32 %f51, 0f00000000;");
            k.line(format!(
                "@%pc{c} ld.global.f32 %f51, [%d28+{}];",
                (d + 1) * 4 + col
            ));
            k.line(format!("mul.f32 %f{tmp}, %f{tmp}, %f1;"));
            k.line(format!("fma.rn.f32 %f{tmp}, %f0, %f51, %f{tmp};"));
            k.line(format!("@%pc{c} st.global.f32 [%d20+{col}], %f{tmp};"));
            k.line(format!("fma.rn.f32 %f40, %f{tmp}, %f{tmp}, %f40;"));
        }
    }
    if removal {
        k.block_sum(40, 41);
        k.line("sqrt.rn.f32 %f41, %f41;");
        k.line("setp.gt.f32 %q4, %f41, 0f00000000;");
        k.line("div.rn.f32 %f42, 0f3F800000, %f41;");
        k.line("selp.f32 %f42, %f42, 0f00000000, %q4;");
        k.line("add.s64 %d22, %d4, %d14;");
        k.line("ld.global.f32 %f43, [%d22];");
        k.line("mul.f32 %f43, %f43, %f1;");
        k.line(format!("ld.global.f32 %f44, [%d13+{}];", (2 * d + 1) * 4));
        k.line("fma.rn.f32 %f43, %f0, %f44, %f43;");
        k.line("@%q3 st.global.f32 [%d22], %f43;");
        k.line("add.s64 %d22, %d6, %d14;");
        k.line("@%q3 st.global.f32 [%d22], %f41;");
        for c in 0..cols {
            let col = THREADS * c * 4;
            k.line(format!("and.pred %q{}, %pc{c}, %q4;", 30 + c));
            k.line(format!("mul.f32 %f45, %f{}, %f42;", 30 + c));
            k.line(format!("@%q{} st.global.f32 [%d21+{col}], %f45;", 30 + c));
        }
    }
    k.line("ret;");
    k.finish()
}

pub fn split_name(d: usize) -> String {
    format!("apply_splits_d{d}")
}

/// One block per (donor, victim) pair: the Gaussian half-mean split of the Burn path.
/// Params: cent, usage, ustat, rcost, axes, pass_sums, pass_counts, donors u32 `[m]`, victims u32 `[m]`,
/// spread f32 `[m]`, zero_pass.
pub fn apply_splits(d: usize) -> String {
    let cols = d.div_ceil(THREADS);
    let names = [
        "cent_ptr",
        "usage_ptr",
        "ustat_ptr",
        "rcost_ptr",
        "axes_ptr",
        "psum_ptr",
        "pcount_ptr",
        "donors_ptr",
        "victims_ptr",
        "spread_ptr",
    ];
    let mut params: Vec<(&str, &str)> = names.iter().map(|n| ("u64", *n)).collect();
    params.push(("u32", "zero_pass"));
    let mut k = Kernel::new(&split_name(d), &params);
    for (i, p) in names.iter().enumerate() {
        k.param_ptr(i, p);
    }
    k.param_u32(20, "zero_pass");
    k.ids();
    k.column_predicates(cols, d);
    k.line("mul.wide.u32 %d12, %r3, 4;");
    k.line("add.s64 %d13, %d7, %d12;");
    k.line("ld.global.u32 %r8, [%d13];");
    k.line("add.s64 %d13, %d8, %d12;");
    k.line("ld.global.u32 %r9, [%d13];");
    k.line("add.s64 %d13, %d9, %d12;");
    k.line("ld.global.f32 %f0, [%d13];");
    k.line("setp.eq.f32 %q1, %f0, 0f00000000;");
    k.line("setp.ne.u32 %q2, %r20, 0;");
    k.line("setp.eq.u32 %q3, %r0, 0;");
    k.line("and.pred %q10, %q1, %q3;");
    k.line("and.pred %q11, %q3, %q2;");
    k.line(format!("mul.wide.u32 %d14, %r8, {};", d * 4));
    k.line(format!("mul.wide.u32 %d15, %r9, {};", d * 4));
    for (donor, victim, base) in [(16, 17, 0), (18, 19, 2), (20, 21, 4), (22, 23, 5)] {
        k.line(format!("add.s64 %d{donor}, %d{base}, %d14;"));
        k.line(format!("add.s64 %d{victim}, %d{base}, %d15;"));
    }
    k.line("mul.wide.u32 %d24, %r8, 4;");
    k.line("mul.wide.u32 %d25, %r9, 4;");
    k.line("cvt.u64.u32 %d26, %r0;");
    k.line("shl.b64 %d26, %d26, 2;");
    for (donor, victim) in [(16, 17), (18, 19), (20, 21), (22, 23)] {
        k.line(format!("add.s64 %d{donor}, %d{donor}, %d26;"));
        k.line(format!("add.s64 %d{victim}, %d{victim}, %d26;"));
    }
    for c in 0..cols {
        let col = THREADS * c * 4;
        k.line(format!("and.pred %q{}, %pc{c}, %q2;", 20 + c));
        k.line("mov.f32 %f1, 0f00000000;");
        k.line(format!("@%pc{c} ld.global.f32 %f1, [%d16+{col}];"));
        k.line("mov.f32 %f2, 0f00000000;");
        k.line(format!("@%pc{c} ld.global.f32 %f2, [%d20+{col}];"));
        k.line("mul.f32 %f3, %f0, %f2;");
        k.line("sub.f32 %f4, %f1, %f3;");
        k.line("add.f32 %f5, %f1, %f3;");
        if c == 0 {
            k.line("abs.f32 %f6, %f1;");
            k.line("add.f32 %f6, %f6, 0f3F800000;");
            k.line("mul.f32 %f6, %f6, 0f358637BD;");
            k.line("@%q10 add.f32 %f5, %f5, %f6;");
        }
        k.line(format!("@%pc{c} st.global.f32 [%d16+{col}], %f4;"));
        k.line(format!("@%pc{c} st.global.f32 [%d17+{col}], %f5;"));
        k.line("mov.f32 %f7, 0f00000000;");
        k.line(format!("@%pc{c} ld.global.f32 %f7, [%d18+{col}];"));
        k.line("mul.f32 %f7, %f7, 0f3F000000;");
        k.line(format!("@%pc{c} st.global.f32 [%d18+{col}], %f7;"));
        k.line(format!("@%pc{c} st.global.f32 [%d19+{col}], %f7;"));
        k.line(format!("@%pc{c} st.global.f32 [%d21+{col}], %f2;"));
        k.line("mov.f32 %f8, 0f00000000;");
        k.line(format!("@%q{} st.global.f32 [%d22+{col}], %f8;", 20 + c));
        k.line(format!("@%q{} st.global.f32 [%d23+{col}], %f8;", 20 + c));
    }
    for (matrix, label) in [(1, "usage"), (3, "rcost")] {
        let _ = label;
        k.line(format!("add.s64 %d27, %d{matrix}, %d24;"));
        k.line(format!("add.s64 %d28, %d{matrix}, %d25;"));
        k.line("ld.global.f32 %f9, [%d27];");
        k.line("mul.f32 %f9, %f9, 0f3F000000;");
        k.line("@%q3 st.global.f32 [%d27], %f9;");
        k.line("@%q3 st.global.f32 [%d28], %f9;");
    }
    k.line("add.s64 %d27, %d6, %d24;");
    k.line("add.s64 %d28, %d6, %d25;");
    k.line("@%q11 st.global.f32 [%d27], %f8;");
    k.line("@%q11 st.global.f32 [%d28], %f8;");
    k.line("ret;");
    k.finish()
}

pub fn finalize_name(d: usize, spherical: bool) -> String {
    format!("finalize_d{d}_s{}", u8::from(spherical))
}

/// Closing means: the exact mean of each cluster's last-pass rows (current position when it had
/// none), unit-normalised for spherical. Params: cent, pass_sums, pass_counts, out.
pub fn finalize(d: usize, spherical: bool) -> String {
    let cols = d.div_ceil(THREADS);
    let names = ["cent_ptr", "psum_ptr", "pcount_ptr", "out_ptr"];
    let params: Vec<(&str, &str)> = names.iter().map(|n| ("u64", *n)).collect();
    let mut k = Kernel::new(&finalize_name(d, spherical), &params);
    for (i, p) in names.iter().enumerate() {
        k.param_ptr(i, p);
    }
    k.ids();
    k.column_predicates(cols, d);
    k.line("mul.wide.u32 %d4, %r3, 4;");
    k.line("add.s64 %d4, %d2, %d4;");
    k.line("ld.global.f32 %f0, [%d4];");
    k.line("setp.gt.f32 %q1, %f0, 0f00000000;");
    k.line("div.rn.f32 %f1, 0f3F800000, %f0;");
    k.line("selp.f32 %f1, %f1, 0f00000000, %q1;");
    k.line(format!("mul.wide.u32 %d5, %r3, {};", d * 4));
    k.line("cvt.u64.u32 %d6, %r0;");
    k.line("shl.b64 %d6, %d6, 2;");
    k.line("add.s64 %d5, %d5, %d6;");
    k.line("add.s64 %d7, %d0, %d5;");
    k.line("add.s64 %d8, %d1, %d5;");
    k.line("add.s64 %d9, %d3, %d5;");
    k.line("mov.f32 %f40, 0f00000000;");
    for c in 0..cols {
        let col = THREADS * c * 4;
        k.line(format!("mov.f32 %f{}, 0f00000000;", 10 + c));
        k.line(format!("@%pc{c} ld.global.f32 %f{}, [%d8+{col}];", 10 + c));
        k.line(format!("mul.f32 %f{}, %f{}, %f1;", 10 + c, 10 + c));
        k.line(format!("mov.f32 %f{}, 0f00000000;", 20 + c));
        k.line(format!("@%pc{c} ld.global.f32 %f{}, [%d7+{col}];", 20 + c));
        k.line(format!(
            "selp.f32 %f{}, %f{}, %f{}, %q1;",
            10 + c,
            10 + c,
            20 + c
        ));
        if spherical {
            k.line(format!(
                "fma.rn.f32 %f40, %f{}, %f{}, %f40;",
                10 + c,
                10 + c
            ));
        }
    }
    if spherical {
        k.block_sum(40, 41);
        k.line("sqrt.rn.f32 %f41, %f41;");
        k.line("setp.gt.f32 %q2, %f41, 0f00000000;");
        k.line("div.rn.f32 %f42, 0f3F800000, %f41;");
        k.line("selp.f32 %f42, %f42, 0f3F800000, %q2;");
    } else {
        k.line("mov.f32 %f42, 0f3F800000;");
    }
    for c in 0..cols {
        let col = THREADS * c * 4;
        k.line(format!("mul.f32 %f{}, %f{}, %f42;", 10 + c, 10 + c));
        k.line(format!("@%pc{c} st.global.f32 [%d9+{col}], %f{};", 10 + c));
    }
    k.line("ret;");
    k.finish()
}

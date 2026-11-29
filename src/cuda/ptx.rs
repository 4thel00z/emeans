/// PTX of `y[i] = a * x[i] + b`, used to check the toolchain.
pub fn scale_add() -> String {
    r#".version 7.0
.target sm_80
.address_size 64

.visible .entry scale_add(
    .param .u64 x_ptr,
    .param .u64 y_ptr,
    .param .f32 a,
    .param .f32 b,
    .param .u32 n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .f32 %f<5>;
    .reg .b64 %rd<8>;

    ld.param.u64 %rd1, [x_ptr];
    ld.param.u64 %rd2, [y_ptr];
    ld.param.f32 %f1, [a];
    ld.param.f32 %f2, [b];
    ld.param.u32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;
    cvta.to.global.u64 %rd3, %rd1;
    cvta.to.global.u64 %rd4, %rd2;
    mul.wide.u32 %rd5, %r5, 4;
    add.s64 %rd6, %rd3, %rd5;
    add.s64 %rd7, %rd4, %rd5;
    ld.global.f32 %f3, [%rd6];
    fma.rn.f32 %f4, %f3, %f1, %f2;
    st.global.f32 [%rd7], %f4;
DONE:
    ret;
}
"#
    .to_string()
}

const THREADS: usize = 256;
const UNROLL: usize = 2;

/// Output row width of [`cluster_stats`]: sums, count, then axis statistic and cost with removal.
pub fn stats_width(d: usize, removal: bool) -> usize {
    if removal {
        2 * d + 2
    } else {
        d + 1
    }
}

struct Text(String);

impl Text {
    fn line(&mut self, text: impl AsRef<str>) {
        self.0.push_str("    ");
        self.0.push_str(text.as_ref());
        self.0.push('\n');
    }

    fn label(&mut self, name: &str) {
        self.0.push_str(name);
        self.0.push_str(":\n");
    }
}

/// Accumulates the `n` compacted rows starting at `%m` of the shared list and advances `%m`.
/// With `removal`, the `n` axis projections share one block reduction.
fn match_rows(t: &mut Text, n: usize, d: usize, removal: bool) {
    let cols = d.div_ceil(THREADS);
    for i in 0..n {
        t.line(format!("add.u32 %tmp, %m, {i};"));
        t.line("shl.b32 %tmp, %tmp, 2;");
        t.line("add.u32 %tmp, %slist, %tmp;");
        t.line(format!("ld.shared.u32 %pl{i}, [%tmp];"));
    }
    for i in 0..n {
        t.line(format!("mul.wide.u32 %rdt, %pl{i}, 4;"));
        t.line("add.s64 %rdt, %ids, %rdt;");
        t.line(format!("ld.global.u32 %idl{i}, [%rdt];"));
    }
    for i in 0..n {
        t.line(format!("mul.wide.u32 %rdr{i}, %idl{i}, {d};"));
        t.line("cvt.u64.u32 %rdt, %t;");
        t.line(format!("add.s64 %rdr{i}, %rdr{i}, %rdt;"));
        t.line(format!("shl.b64 %rdr{i}, %rdr{i}, 2;"));
        t.line(format!("add.s64 %rdr{i}, %rows, %rdr{i};"));
        for c in 0..cols {
            t.line(format!("mov.f32 %xr{i}_{c}, 0f00000000;"));
            t.line(format!(
                "@%pc{c} ld.global.f32 %xr{i}_{c}, [%rdr{i}+{}];",
                THREADS * c * 4
            ));
        }
        if removal {
            t.line(format!("mul.wide.u32 %rdt, %pl{i}, 4;"));
            t.line("add.s64 %rdt, %margin, %rdt;");
            t.line(format!("ld.global.f32 %cfr{i}, [%rdt];"));
        }
    }
    if removal {
        for i in 0..n {
            t.line(format!("mov.f32 %part{i}, 0f00000000;"));
            for c in 0..cols {
                t.line(format!("sub.f32 %ym, %xr{i}_{c}, %cen{c};"));
                t.line(format!("fma.rn.f32 %part{i}, %ym, %axs{c}, %part{i};"));
            }
        }
        for delta in [16, 8, 4, 2, 1] {
            for i in 0..n {
                t.line(format!(
                    "shfl.sync.bfly.b32 %other, %part{i}, {delta}, 31, 0xffffffff;"
                ));
                t.line(format!("add.f32 %part{i}, %part{i}, %other;"));
            }
        }
        t.line("shl.b32 %tmp, %warp, 2;");
        t.line("add.u32 %tmp, %sred, %tmp;");
        for i in 0..n {
            t.line(format!("@%p4 st.shared.f32 [%tmp+{}], %part{i};", i * 32));
        }
        t.line("bar.sync 0;");
        for i in 0..n {
            t.line(format!("ld.shared.f32 %pis{i}, [sh_red+{}];", i * 32));
            for w in 1..8 {
                t.line(format!(
                    "ld.shared.f32 %other, [sh_red+{}];",
                    i * 32 + w * 4
                ));
                t.line(format!("add.f32 %pis{i}, %pis{i}, %other;"));
            }
        }
        t.line("bar.sync 0;");
    }
    for i in 0..n {
        for c in 0..cols {
            t.line(format!("add.f32 %acc{c}, %acc{c}, %xr{i}_{c};"));
            if !removal {
                continue;
            }
            t.line(format!("sub.f32 %ym, %xr{i}_{c}, %cen{c};"));
            t.line(format!("fma.rn.f32 %axa{c}, %pis{i}, %ym, %axa{c};"));
        }
        if removal {
            t.line(format!("add.f32 %cost, %cost, %cfr{i};"));
        }
    }
    t.line(format!("add.u32 %m, %m, {n};"));
}

pub fn cluster_stats_name(d: usize, removal: bool) -> String {
    format!("cluster_stats_d{d}_r{}", u8::from(removal))
}

/// One block per cluster. The block scans the batch labels in index order, compacts the rows of
/// its cluster with warp ballots and accumulates them in registers, so the float sums are
/// deterministic and need no atomics. `d` is a compile-time constant: each thread owns
/// `ceil(d / 256)` columns. With `removal` it also accumulates `sum p y` (y = x - c, p = y . axis)
/// and `sum margin`.
pub fn cluster_stats(d: usize, removal: bool) -> String {
    let cols = d.div_ceil(THREADS);
    let width = stats_width(d, removal);
    let mut t = Text(String::new());
    t.0.push_str(".version 7.0\n.target sm_80\n.address_size 64\n\n");
    t.0.push_str(&format!(
        ".visible .entry {}(\n    .param .u64 rows_ptr,\n    .param .u64 ids_ptr,\n    .param .u64 labels_ptr,\n    .param .u64 cent_ptr,\n    .param .u64 axes_ptr,\n    .param .u64 margin_ptr,\n    .param .u64 out_ptr,\n    .param .u32 batch\n)\n{{\n",
        cluster_stats_name(d, removal)
    ));
    t.line(".reg .pred %p<8>;");
    t.line(format!(".reg .b32 %pl<{UNROLL}>, %idl<{UNROLL}>;"));
    t.line(format!(".reg .b64 %rdr<{UNROLL}>;"));
    t.line(format!(
        ".reg .f32 %cfr<{UNROLL}>, %part<{UNROLL}>, %pis<{UNROLL}>;"
    ));
    for i in 0..UNROLL {
        t.line(format!(".reg .f32 %xr{i}_<{cols}>;"));
    }
    t.line(format!(".reg .pred %pc<{cols}>;"));
    t.line(".reg .b32 %j, %t, %lane, %warp, %b, %base, %pos, %lab, %ballot, %wcnt, %lower, %woff, %total, %m, %p, %id, %count, %lt, %tmp, %tmp2, %slist, %sred, %swarp, %w0, %w1, %w2, %w3, %w4, %w5, %w6, %w7;");
    t.line(".reg .b64 %rows, %ids, %labels, %cent, %axes, %margin, %out, %rdrow, %rdcen, %rdax, %rdout, %rdt;");
    t.line(".reg .f32 %other, %cost, %zero, %cf, %ym;");
    t.line(format!(
        ".reg .f32 %acc<{cols}>, %axa<{cols}>, %cen<{cols}>, %axs<{cols}>;"
    ));
    t.line(".shared .align 4 .b32 sh_warp[8];");
    t.line(format!(".shared .align 4 .b32 sh_list[{THREADS}];"));
    t.line(format!(".shared .align 4 .b32 sh_red[{}];", 8 * UNROLL));
    t.line("ld.param.u64 %rows, [rows_ptr];");
    t.line("ld.param.u64 %ids, [ids_ptr];");
    t.line("ld.param.u64 %labels, [labels_ptr];");
    t.line("ld.param.u64 %cent, [cent_ptr];");
    t.line("ld.param.u64 %axes, [axes_ptr];");
    t.line("ld.param.u64 %margin, [margin_ptr];");
    t.line("ld.param.u64 %out, [out_ptr];");
    t.line("ld.param.u32 %b, [batch];");
    for name in ["rows", "ids", "labels", "cent", "axes", "margin", "out"] {
        t.line(format!("cvta.to.global.u64 %{name}, %{name};"));
    }
    t.line("mov.u32 %j, %ctaid.x;");
    t.line("mov.u32 %t, %tid.x;");
    t.line("and.b32 %lane, %t, 31;");
    t.line("shr.u32 %warp, %t, 5;");
    t.line("mov.u32 %swarp, sh_warp;");
    t.line("mov.u32 %slist, sh_list;");
    t.line("mov.u32 %sred, sh_red;");
    t.line("mov.f32 %zero, 0f00000000;");
    t.line("mov.f32 %cost, 0f00000000;");
    t.line("mov.u32 %count, 0;");
    t.line("mov.u32 %lt, %lanemask_lt;");
    t.line(format!("mul.wide.u32 %rdcen, %j, {d};"));
    t.line("cvt.u64.u32 %rdt, %t;");
    t.line("add.s64 %rdcen, %rdcen, %rdt;");
    t.line("shl.b64 %rdcen, %rdcen, 2;");
    t.line("add.s64 %rdax, %axes, %rdcen;");
    t.line("add.s64 %rdcen, %cent, %rdcen;");
    for c in 0..cols {
        let col = THREADS * c;
        t.line(format!("add.u32 %tmp, %t, {col};"));
        t.line(format!("setp.lt.u32 %pc{c}, %tmp, {d};"));
        t.line(format!("mov.f32 %acc{c}, 0f00000000;"));
        t.line(format!("mov.f32 %axa{c}, 0f00000000;"));
        t.line(format!("mov.f32 %cen{c}, 0f00000000;"));
        t.line(format!("mov.f32 %axs{c}, 0f00000000;"));
        if removal {
            t.line(format!(
                "@%pc{c} ld.global.f32 %cen{c}, [%rdcen+{}];",
                col * 4
            ));
            t.line(format!(
                "@%pc{c} ld.global.f32 %axs{c}, [%rdax+{}];",
                col * 4
            ));
        }
    }
    t.line("mov.u32 %base, 0;");
    t.label("CHUNK");
    t.line("setp.ge.u32 %p1, %base, %b;");
    t.line("@%p1 bra FINISH;");
    t.line("add.u32 %pos, %base, %t;");
    t.line("mov.u32 %lab, 0xffffffff;");
    t.line("setp.lt.u32 %p2, %pos, %b;");
    t.line("mul.wide.u32 %rdt, %pos, 4;");
    t.line("add.s64 %rdt, %labels, %rdt;");
    t.line("@%p2 ld.global.u32 %lab, [%rdt];");
    t.line("setp.eq.u32 %p3, %lab, %j;");
    t.line("vote.sync.ballot.b32 %ballot, %p3, 0xffffffff;");
    t.line("popc.b32 %wcnt, %ballot;");
    t.line("and.b32 %tmp, %ballot, %lt;");
    t.line("popc.b32 %lower, %tmp;");
    t.line("setp.eq.u32 %p4, %lane, 0;");
    t.line("shl.b32 %tmp, %warp, 2;");
    t.line("add.u32 %tmp, %swarp, %tmp;");
    t.line("@%p4 st.shared.u32 [%tmp], %wcnt;");
    t.line("bar.sync 0;");
    for w in 0..8 {
        t.line(format!("ld.shared.u32 %w{w}, [sh_warp+{}];", w * 4));
    }
    t.line("mov.u32 %woff, 0;");
    t.line("mov.u32 %total, 0;");
    for w in 0..8 {
        t.line(format!("add.u32 %total, %total, %w{w};"));
        t.line(format!("setp.lt.u32 %p5, {w}, %warp;"));
        t.line(format!("@%p5 add.u32 %woff, %woff, %w{w};"));
    }
    t.line("add.u32 %tmp, %woff, %lower;");
    t.line("shl.b32 %tmp, %tmp, 2;");
    t.line("add.u32 %tmp, %slist, %tmp;");
    t.line("@%p3 st.shared.u32 [%tmp], %pos;");
    t.line("bar.sync 0;");
    t.line("mov.u32 %m, 0;");
    t.label("MATCH");
    t.line("setp.ge.u32 %p6, %m, %total;");
    t.line("@%p6 bra MATCH_END;");
    t.line("sub.u32 %tmp2, %total, %m;");
    t.line(format!("setp.lt.u32 %p6, %tmp2, {UNROLL};"));
    t.line("@%p6 bra MATCH_ONE;");
    match_rows(&mut t, UNROLL, d, removal);
    t.line("bra MATCH;");
    t.label("MATCH_ONE");
    match_rows(&mut t, 1, d, removal);
    t.line("bra MATCH;");
    t.label("MATCH_END");
    t.line("add.u32 %count, %count, %total;");
    t.line("bar.sync 0;");
    t.line("add.u32 %base, %base, 256;");
    t.line("bra CHUNK;");
    t.label("FINISH");
    t.line(format!("mul.wide.u32 %rdout, %j, {};", width * 4));
    t.line("add.s64 %rdout, %out, %rdout;");
    t.line("cvt.u64.u32 %rdt, %t;");
    t.line("shl.b64 %rdt, %rdt, 2;");
    t.line("add.s64 %rdt, %rdout, %rdt;");
    for c in 0..cols {
        t.line(format!(
            "@%pc{c} st.global.f32 [%rdt+{}], %acc{c};",
            THREADS * c * 4
        ));
        if removal {
            t.line(format!(
                "@%pc{c} st.global.f32 [%rdt+{}], %axa{c};",
                (d + 1 + THREADS * c) * 4
            ));
        }
    }
    t.line("setp.eq.u32 %p7, %t, 0;");
    t.line("cvt.rn.f32.u32 %cf, %count;");
    t.line(format!("@%p7 st.global.f32 [%rdout+{}], %cf;", d * 4));
    if removal {
        t.line(format!(
            "@%p7 st.global.f32 [%rdout+{}], %cost;",
            (2 * d + 1) * 4
        ));
    }
    t.line("ret;");
    t.0.push_str("}\n");
    t.0
}

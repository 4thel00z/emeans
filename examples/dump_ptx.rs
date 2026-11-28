//! Writes the generated PTX files to the directory given as the first argument.
use emeans_gpu::cuda::ptx;

fn main() -> std::io::Result<()> {
    let dir = std::env::args().nth(1).unwrap_or_else(|| "ptx".to_string());
    std::fs::create_dir_all(&dir)?;
    std::fs::write(format!("{dir}/scale_add.ptx"), ptx::scale_add())?;
    for d in [8usize, 64, 70, 300, 1024, 4096] {
        for removal in [false, true] {
            let name = ptx::cluster_stats_name(d, removal);
            std::fs::write(format!("{dir}/{name}.ptx"), ptx::cluster_stats(d, removal))?;
        }
    }
    use emeans_gpu::cuda::assign_ptx::{self, Epilogue, Loads};
    for d in [8usize, 70, 1024] {
        for epilogue in [Epilogue::Dots, Epilogue::Top2] {
            for loads in [
                Loads::Plain,
                Loads::Async,
                Loads::Deep4,
                Loads::Deep3K64,
                Loads::PlainK64,
                Loads::Async2K64,
                Loads::Big2K64,
                Loads::Big3K64,
                Loads::Big64N,
                Loads::Big64N3,
            ] {
                let name = assign_ptx::name(d, epilogue, loads);
                std::fs::write(
                    format!("{dir}/{name}.ptx"),
                    assign_ptx::assign(d, epilogue, loads),
                )?;
            }
        }
    }
    use emeans_gpu::cuda::train_ptx as tp;
    std::fs::write(format!("{dir}/gather_ids.ptx"), tp::gather_ids())?;
    std::fs::write(format!("{dir}/advance.ptx"), tp::advance())?;
    for spherical in [false, true] {
        std::fs::write(
            format!("{dir}/objective_s{}.ptx", u8::from(spherical)),
            tp::objective(spherical),
        )?;
    }
    for d in [8usize, 70, 1024, 2048] {
        let d_pad = assign_ptx::padded_d(d);
        for spherical in [false, true] {
            std::fs::write(
                format!("{dir}/{}.ptx", tp::prep_name(d, spherical)),
                tp::prep_centroids(d, spherical, d_pad),
            )?;
            std::fs::write(
                format!("{dir}/{}.ptx", tp::finalize_name(d, spherical)),
                tp::finalize(d, spherical),
            )?;
        }
        for removal in [false, true] {
            std::fs::write(
                format!("{dir}/{}.ptx", tp::update_name(d, removal)),
                tp::update(d, removal),
            )?;
        }
        std::fs::write(
            format!("{dir}/{}.ptx", tp::split_name(d)),
            tp::apply_splits(d),
        )?;
    }
    Ok(())
}

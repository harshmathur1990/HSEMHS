# Run modes

One example configuration per mode. Run from `HSEMHS/`:

    [mpiexecjl -n R] julia --project=. -t T scripts/run.jl config/modes/<mode>.toml

| `run.mode` | grid | what it computes |
|---|---|---|
| `column-hse-z` | height | hydrostatic columns |
| `column-hse-ltau` | log10 τ500 | hydrostatic columns in τ: P(τ), z(τ), ρ(τ), aligned on P + B²/2μ₀ |
| `column-hse-logm` | log10 column mass | hydrostatic columns in m: P = g m, z(m), τ(m), aligned on P + B²/2μ₀ |
| `mhs-poisson-z` | height | column HSE, then the Poisson-type pressure step below `poisson.z_cut_m` (T, B fixed) |
| `mhs-poisson-ltau` | log10 τ500 | column HSE in τ, then one Gauss–Newton solve for ln P(τ) and the column heights |
| `mhs-poisson-ltau` (`-nocut.toml`) | log10 τ500 | the same without a cut: every level solved, the no-cut operators, provisional hybrid settings |
| `mhs-poisson-logm` | log10 column mass | as `mhs-poisson-ltau` on the mass grid, below `poisson.logm_cut` |
| `full-mhs-z` | height | joint Gauss–Newton solve of P and B on a staggered grid (experimental) |

The input paths (`../IO/...`) are examples: point `input.file` at your own file. Every config uses the LTE table
`cache/eos_table_fullz.h5` (see Installation in the manual).

The manual (`docs/`, on Read the Docs) describes the modes, the input files, every key, running with MPI and threads, and
the output files.

# HSEMHS

HSEMHS builds the thermodynamic atmosphere that goes with a given temperature and magnetic field: gas pressure, density,
electron density, optical depth at 500 nm and, on optical-depth or column-mass grids, the geometric height of every
level. The input can be the output of a Stokes inversion (T and B on log τ₅₀₀ or column mass) or a simulation cube on
a height grid.

The simplest answer is hydrostatic equilibrium in each column. The magnetohydrostatic (MHS) modes add the horizontal
force balance, including the Lorentz force, which couples neighbouring pixels and produces, for example, the Wilson
depression of strong-field regions.

| Mode | Grid | |
|---|---|---|
| `column-hse-ltau`, `column-hse-logm`, `column-hse-z` | log τ₅₀₀, log column mass, height | hydrostatic columns |
| `mhs-poisson-ltau`, `mhs-poisson-logm`, `mhs-poisson-z` | log τ₅₀₀, log column mass, height | horizontal force balance with the field fixed |
| `full-mhs-z` | height | pressure and a divergence-free field adjusted together (experimental) |

The code is in Julia, runs with MPI and threads, reads and writes HDF5 (netCDF4), and can be called from Julia code
with derivatives (adjoints and tangents) for use inside inversions.

| Path | |
|---|---|
| `HSEMHS/` | the Julia package: `src/`, the entry point `scripts/run.jl`, a configuration per mode in `config/modes/`, `test/` |
| `HSEMHS/scripts/inputs/` | input builders (from a Bifrost snapshot and a MULTI3D run) |
| `HSEMHS/reports/` | the runs of the paper and the equation-of-state envelope |
| `wittman-eos/` | the Wittmann equation-of-state source and partition functions |
| `docs/` | the user manual (Read the Docs) and the derivation and implementation documents of each mode |

## Start

```bash
git clone https://github.com/harshmathur1990/HSEMHS.git && cd HSEMHS/HSEMHS
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.build("WittBifrostEOS")'
julia --project=. -t 32 scripts/run.jl config/eos_table_bifrost385_fullz.toml          # the EOS table, once
julia --project=. -t 32 scripts/run.jl config/modes/mhs-poisson-ltau.toml               # after pointing it at your input
```

The manual is on [Read the Docs](https://hsemhs.readthedocs.io) and in [`docs/`](docs/index.md): installation, a quick
start, the modes, input files, every configuration key, running with MPI and threads, output files, the Julia API and
the known limitations.

## Tests

```bash
HSEMHS_PYTHON=$(which python3) julia --project=. -t 16 test/runtests.jl     # from HSEMHS/; needs numpy and h5py
```

## License and citation

MIT License (`LICENSE`). The Wittmann EOS code in `wittman-eos/` is third-party and keeps its own terms. Please cite
H. Mathur et al., *Recovering solar atmospheric geometry with magnetohydrostatic constraints on optical-depth and
column-mass grids* (A&A, in preparation).

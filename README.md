# HSEMHS: hydrostatic and magnetohydrostatic solar atmospheres

HSEMHS builds thermodynamic atmospheres (gas pressure, density, electron density, optical depth at 500 nm and, on
optical-depth grids, geometric heights) from a supplied **temperature** and **magnetic field**. The input can be on a
geometric-height grid (a simulation snapshot such as Bifrost) or on an optical-depth grid (the output of a Stokes
inversion). The physics goes from independent hydrostatic columns to progressively more coupled magnetohydrostatic (MHS)
approximations. The Julia package lives in `HSEMHS/`; this file is the entry point.

**Status (25 Nov 2026, `main`).** All seven modes below are implemented and run with MPI + threads, and all have
derivation and implementation PDFs ([Documentation](#documentation)). The six fixed-B modes have an adjoint
([Adjoint of the embedded equilibrium](#adjoint-of-the-embedded-equilibrium)), and the Poisson modes thread over all columns
of a rank ([Running](#running)). The six fixed-B modes take a viewing angle (μ, azimuth). The
τ-grid and column-mass modes read their input as already along that line of sight, and the height modes compute τ along it (see
[Viewing angle](#viewing-angle)). That is not the same as scientifically converged results: see
[Stopping, status and what "finished" means](#stopping-status-and-what-finished-means), the
[release result table](#release-result-table-τ-grid-modes-29-oct-2026) and [Known limitations](#known-limitations).
On the full 504² Bifrost cube `mhs-poisson-ltau` returns valid atmospheres at every μ tested but **does not meet its stopping
rule within the default 25 steps at any μ** (status `max_iter`, 29 Oct); on the 252² paper inputs it converges in 6–37 steps,
1.5–3.6 min on one node (26 Nov); `mhs-poisson-z` reached its step limit while still
decreasing, and `full-mhs-z` has not reached its stopping rule in any production run. Before using a τ-grid mode, read
[What the τ-grid modes are and are not](#what-the-τ-grid-modes-are-and-are-not).

## Conventions

* SI units internally and in all outputs (Pa, kg m⁻³, K, T, m). Gravity points along −ẑ, `g = 274 m s⁻²` for the Sun.
* `z` grows upward, but **vertical arrays are stored top level first** (z strictly decreasing; τ increasing).
* Periodic boundaries in `x` and `y`; finite top and bottom.
* Optical depth `τ₅₀₀` is the extinction (absorption + scattering) at 500 nm integrated downward from the top; the level
  `τ₅₀₀ = 1` is the photosphere seen in the continuum. Spectral lines form over ranges of optical depth (their contribution
  functions), so `τ₅₀₀ = 1` is a reference surface, not the formation height of every diagnostic.

## The seven modes

The basic equation is the static force balance

    −∇P + J×B − ρ g ẑ = 0,   J = ∇×B / μ₀,   ρ = ρ(T, P) from the equation of state.

The modes differ in what is held fixed and what is solved:

| `run.mode` | Fixed | Solved | Principal code | MPI ownership |
|---|---|---|---|---|
| `column-hse-z` | T (on z) | P in each column independently (dP/dz = −ρg), anchored at one level | `src/RunColumnHSE.jl`, `src/ColumnHSE.jl` | 2-D x/y blocks, complete z columns |
| `column-hse-ltau` | T, B (on τ) | P(τ) and heights z(τ) per column from the opacity; optional total-pressure alignment | `src/RunModes.jl`, `src/PoissonTau.jl` (`column_hse_tau`) | x slabs |
| `column-hse-logm` | T, B (on log₁₀ m) | P = g m and heights z(m) per column from ρ; τ₅₀₀(m) computed; optional total-pressure alignment | `src/RunModes.jl`, `src/PoissonTau.jl` (`column_hse_tau`, `mass = true`) | x slabs |
| `mhs-poisson-z` | T, B (on z) | P by weighted least squares of the force residual below `z_cut`; HSE above | `src/RunModes.jl`, `src/PoissonZ.jl` | x slabs |
| `mhs-poisson-ltau` | T, B (on τ) | P(τ) and the column geometry jointly below the τ cut; τ-HSE above | `src/RunModes.jl`, `src/PoissonTau.jl` (`solve_tau`) | x slabs |
| `mhs-poisson-logm` | T, B (on log₁₀ m) | P(m) and the column geometry jointly below the mass cut; HSE above: the solver of `mhs-poisson-ltau` | `src/RunModes.jl`, `src/PoissonTau.jl` (`solve_tau`, `mass = true`) | x slabs |
| `full-mhs-z` | T (on z) | P and a divergence-free face field B jointly (staggered vector potential) | `scripts/run.jl` → `scripts/m5_bifrost/m5h_fullres.jl`, `src/MHSStaggered.jl`, `src/MHSJointGN.jl` | 2-D x/y blocks |

The `mhs-poisson` modes keep **B fixed**: they can reduce, but in general not remove, the force imbalance (a fixed field
cannot hold up every horizontal density contrast). Only `full-mhs-z` **adjusts B**. Moving the τ surfaces in the τ-grid
modes while keeping the B values on them does not enforce a discrete ∇·B = 0; only `full-mhs-z` has ∇·B = 0 exactly
(B = curl A on a staggered grid).

### What the τ-grid modes are and are not

The τ-grid modes (`column-hse-ltau`, `mhs-poisson-ltau`) exist to turn an inversion's output into a full
thermodynamic atmosphere. Everything below applies to both unless named.

**What they are**

* **A reconstruction on the input's τ axis.** T and B are held fixed on the log₁₀ τ₅₀₀ levels they were given. The modes
  solve for P(τ), ρ, nₑ, χ₅₀₀ and one vertical height z per node.
  * `column-hse-ltau` balances each column on its own.
  * `mhs-poisson-ltau` also minimises the weighted force residual −∇P + J×B − ρg ẑ across columns below `logtau_cut`, with
    τ-hydrostatic layers above.
* **Heights relative to a gauge.** z is vertical in the local solar frame, gauged so that mean z(τ_LOS = 1) = 0. Column
  offsets come from the total-pressure alignment (column HSE) or from the solve (MHS).
* **Budget-limited by default** (`mhs-poisson-ltau`). On a full 504² cube it ended at `max_steps` (status `max_iter`) at
  every μ tested (29 Oct 2026). On the 252² inputs of the paper every run at the default cut converged (qualified stop) in
  6–37 steps, with `max_steps = 100` (26 Nov 2026). `valid = true` means the fields are physically usable, not that the
  force balance converged: check `status`.
* **Fast enough for an inversion loop.** On one hyades node (8 ranks × 8 threads, one rank per NUMA domain; 26 Nov 2026), for
  252² × 95:
  * column HSE: about 1 min wall time, of which the solve is about 10 s (the rest is start-up and I/O);
  * the MHS solve to a qualified stop: 1.5–3.6 min wall time, 41–162 s of it in the solve, against 1.8–18 min with the code
    of 10 Nov ([`paper_252_2026-11-26`](HSEMHS/reports/paper_252_2026-11-26/README.md); settings `lm = "gain"`,
    `forcing = "ew"`, `precond = "switch"`);
  * a fixed 25 steps + polish: 63.5–67 s, against 631 s on one rank × 64 threads before the threading
    ([Poisson modes after the threading](#poisson-modes-after-the-threading-25-nov-2026)).

  The 504² × 95 cube has not been timed since; before the threading its 25 steps took 6.5–26 min on one node
  ([release table](#release-result-table-τ-grid-modes-29-oct-2026)).

**What they are not**

* **Not an exact equilibrium.** B is fixed, so the residual can be reduced but in general not removed. Moving τ surfaces
  with B kept on them does not keep ∇·B = 0.
* **Not a radiative-transfer or viewing-angle converter.** T(τ) and B(τ) are returned unchanged, so anything set by
  T(τ_LOS) — the continuum intensity, limb darkening, line formation — is exactly what the input had. Setting `view.mu`
  does **not** turn a disk-centre cube into an off-centre view. It declares that the input *already is* one.
* **Not valid with a mismatched μ.** `view.mu < 1` requires T and B on τ counted **along the line of sight at that μ**, on
  deprojected footprints (see [Viewing angle](#viewing-angle)). A vertical-τ (μ = 1) cube must run with
  μ = 1.
  * Measured on a vertical-τ cube run as μ = 0.5 inclined (2 Nov 2026,
    [`HSEMHS/reports/mu_mismatch_2026-11-02/`](HSEMHS/reports/mu_mismatch_2026-11-02/README.md)): column HSE barely
    changed (z(τ = 1) rms 5.7 km; P × 0.665).
  * `mhs-poisson-ltau` was badly wrong: 460× the initial force imbalance, a 3× rougher τ = 1 surface, a ±150 km
    large-scale pattern tied to the field layout along the tilt, and strong-field depressions turned into elevations.
  * To model an off-centre view of a 3-D atmosphere there are two routes. Run a height mode with `[view]`, which
    integrates τ along the slanted rays through the cube. Or build a slanted-ray τ input from the height-grid cube
    (`HSEMHS/scripts/inputs/make_tau_input.jl`).
* **Not converged unless the status says so.** Callers must read `status`/`reason` (embedding API) or the exit code (2 =
  valid, not converged). An embedding caller that checks only `valid` will accept a `:max_steps` atmosphere silently.
* **Not absolute heights, and not reliable at the top.** Heights depend on the gauge, the top closure and the alignment.
  Where the input's top levels are coronal (MK temperatures), their τ-hydrostatic heights can reach tens of Mm and carry
  no meaning.
* **Not bitwise reproducible.** Results from different thread counts, CPUs or rank counts agree only to rounding, which a
  budget-limited solve can amplify (see [Known limitations](#known-limitations)).

Other `run.mode` values: `column_hse` (alias of `column-hse-z`), and the auxiliary modes `gate0` (input audit and EOS
envelope), `eos_table` (builds the EOS/opacity table) and `screening`. The schema also lists a legacy `mhs`, which has no
implementation in `run_config`; it is not a sixth solver.

### The column-mass modes

`column-hse-logm` and `mhs-poisson-logm` take T and B on a log₁₀ m axis and find P, ρ, χ₅₀₀, τ₅₀₀ and z. They use the τ-grid
machinery ([Methods in brief](#methods-in-brief)) with one physical difference: P = g m needs no opacity, so the top closure and
column pressures do not depend on it, and τ₅₀₀ becomes an output.

* **The axis is m along the line of sight, as τ in the τ modes.** An inversion knows only T and B per ray, not ρ, z, P or χ₅₀₀, so
  it cannot resample a ray onto vertical columns. Each pixel is one ray on a common log₁₀ m_LOS axis. The input contract is the
  [τ-grid one](#viewing-angle): T and B must be on m along the line of sight at the μ of the run.
* **`poisson.logm_cut = −0.5`** (default; m in kg m⁻²) is the equivalent of `logtau_cut = −4`: on the Bifrost snapshot, log τ = −4
  has median log₁₀(P/g) = −0.49 (p1 −0.95, p99 −0.30), and log₁₀ m = −0.5 has median log τ = −3.98 (p1 −4.24, p99 −3.34). The two
  surfaces match in the median only, since the opacity varies with T. In the snapshot the cut lies about 544 km above the median
  τ = 1 surface, at median T 4300 K and P 91 Pa: the temperature minimum, the base of the chromosphere.
* **The chromosphere is not force-balanced.** Everything above the cut (nearly all the chromosphere, the transition region and the
  corona) keeps P = g m. On the snapshot that gives rms Δ ln P 0.54 and rms Δz about 1065 km at log₁₀ m < −1.
* **Results on the cube are in [Measured performance](#column-mass-modes-on-the-bifrost-cube-23-nov-2026).** They are for an input
  whose m comes from the snapshot's true ρ and P, which an inversion does not have.

## Methods in brief

Detailed derivations: the physics PDFs in [`docs/physics/`](docs/physics); implementation, configuration, verification
and timings: [`docs/technical/`](docs/technical).

* **Height-grid HSE** (`column-hse-z`): `d ln P/dz = −1/H(T,P)` per column, RK4 with substep doubling (n vs 2n substeps,
  tolerance 1e-6 in ln P, up to 64), `ln T` linear in z between levels; one pressure `P_ref` prescribed at the anchor level
  (bottom by default) of **every column**.
* **τ-grid HSE** (`column-hse-ltau`): `d ln P/d ln τ = gτρ/(χP)`, `dz/d ln τ = −τ/χ`, Heun substeps; top closure
  `P_top = g τ_top/κ_top` (κ = χ/ρ constant above the top level). With P = g m this is d ln m/d ln τ = τ/(κm) and
  dz = −dm/ρ, so heights strictly decrease; the rise of ln P is not limited (below a hot-over-cool interface the cool
  layer's low opacity genuinely needs a large column mass per unit τ), and a column whose pressure would leave the EOS
  table is reported as failed rather than altered. (Until `embedding-api` the rise was capped at `tau_grid.cap_per_dex`,
  which left capped intervals with zero thickness.) Columns are
  aligned by equal `P + B²/2μ₀` at one height (an approximation: magnetic tension neglected), then a global gauge sets
  the mean height of τ = 1 to zero. No externally supplied reference pressure is needed, but the top closure and the
  alignment are modelling choices, and absolute heights are relative to the gauge, not measured.
* **Column-mass HSE** (`column-hse-logm`): dm = ρ dz has the form of dτ = χ dz, so the τ equations hold with τ → m, χ → ρ:
  `dz/d ln m = −m/ρ` and `d ln P/d ln m = g m/P`, whose solution with the top closure `P_top = g m_top` is `P = g m`, with no
  opacity in it. τ₅₀₀ is then an output, `dτ = (χ/ρ) m d ln m` with `τ_top = (χ/ρ) m_top`, the closure of the τ axis. Same
  alignment and gauge (mean z(τ = 1) = 0). On one atmosphere the τ and mass axes agree only as the levels are refined, at
  second order (`test_logm.jl`): T is linear in a different coordinate, which matters where one level holds many decades of
  the other axis.
* **Pressure-only Poisson-type solvers** (`mhs-poisson-z`, `mhs-poisson-ltau`, `mhs-poisson-logm`): minimise a weighted sum of squares of
  the relative force residual `R = F/P` (weights from the start state, fixed), in the region below the cut; matrix-free
  Gauss–Newton with PCG, a backtracking line search (z) or Levenberg–Marquardt with whole-step scaling (τ), and
  preconditioners built per horizontal Fourier mode (a distributed FFT). They minimise a residual; they do not guarantee
  an exact equilibrium.
* **Full MHS** (`full-mhs-z`): P, ρ, T at cell centres; vector potential and currents on edges; face field
  `B = A_ref curl Ã + b̄ ẑ` (∇·B = 0 to round-off by construction). Φ = force term + data term (face B against the input
  field, in units of σ) + smoothness of the field change + a grid-scale current penalty; analytic adjoints and
  Gauss–Newton Hessian products. The pressure gauge is the **area-weighted mean of ln P** over the bottom plane (a
  geometric-mean pressure, not an arithmetic mean). Default step control: backtracking line search; a trust-region variant
  is retained. No hard face bounds or barrier in the default driver (those were separate M5g experiments).
  σ is a specified penalty scale on the field change (uniform 5 G in the mode config), not an observational uncertainty
  and not a hard acceptance bound.
* **Equation of state and opacity:** Wittmann's LTE EOS with
  solar abundances, H₂, an H/He Saha branch above a switch temperature, and the 5000 Å continuum extinction, tabulated in
  (ln T, ln P) with bicubic Hermite interpolation and derivatives. All of it, the shim around the C++ code, and the NLTE
  correction are the package [WittBifrostEOS](https://github.com/harshmathur1990/WittBifrostEOS), which FFNOInversion
  uses too; HSEMHS keeps `build_eos_table` (`src/eos/BuildTable.jl`) and the Gate 0 envelope (`src/eos/Envelope.jl`). The table records its envelope; calls
  outside it return an error status. Build provenance is in `config/eos_table_bifrost385_fullz.toml`. Experimental and off
  by default: the hydrogen ionization of non-equilibrium Bifrost runs in place of Saha's, `eos.model = "nlte"`
  ([NLTE equation of state (experimental)](#nlte-equation-of-state-experimental)).

## Installation

Recorded environment: Julia **1.13.1** (`HSEMHS/Manifest.toml`); `Project.toml` declares compatibility from 1.10, but
only 1.13.1 has been used. Prerequisites: a C++17 compiler (for the EOS library), an MPI runtime compatible with MPI.jl
(the default MPICH_jll is used here), Python 3 with `numpy` and `h5py` for the test oracles and post-processing, and a
TeX installation (`pdflatex` with `extarticle`, `tikz`, `tabularx`, `lmodern`, `titlesec`) for the documents.

```sh
cd HSEMHS
julia --project=. -e 'using Pkg; Pkg.instantiate()'            # Julia dependencies
julia --project=. -e 'using Pkg; Pkg.build("WittBifrostEOS")' # compiles WittBifrostEOS's libwitt for this platform
julia --project=. -e 'using MPI; MPI.install_mpiexecjl()'      # installs ~/.julia/bin/mpiexecjl matching MPI.jl's MPI
julia --project=. -e 'using HSEMHS'                            # precompiles; must finish without error
```

WittBifrostEOS's `deps/witt/build.jl` patches the Wittmann source into `witt_shim.cpp` by counted replacements and
compiles it into a scratch space (`WittBifrostEOS.build_libwitt(dir)` and `WITTBIFROSTEOS_LIBWITT` build and load another);
the partition-function file is `wittman-eos/pf_Kurucz.input` (`eos.pf_file`, path relative to `HSEMHS/`), the same file
as WittBifrostEOS's `data/pf_Kurucz.input`. `Project.toml` pins WittBifrostEOS by Git revision (`[sources]`, Julia ≥ 1.11).

## Data and the EOS table

`IO/`, `HSEMHS/cache/` and `HSEMHS/out/` are **not in git** (`.gitignore`). In the original checkout `IO` is a symlink to
a cluster directory; after a fresh clone you must supply the input cubes and build the table.

| File (in `IO/`) | Grid | Used by | Origin |
|---|---|---|---|
| `BIFROST_en024048_hion_0_504_0_504.nc` | 504 × 504 × 496, −2.44 … 14.37 Mm | `gate0` | Bifrost en024048_hion snapshot 385 |
| `input-mhs-hse.nc` | 504 × 504 × 177, −0.49 … 2.98 Mm | `column-hse-z`, `mhs-poisson-z` | `HSEMHS/scripts/inputs/make_hse_input.py` (default crop) |
| `input-mhs-hse-fullz.nc` | 504 × 504 × 496 | `full-mhs-z` | `make_hse_input.py` over all levels (`crop_source_levels` 0–495) |
| `tau252/input_m3d_mu1.0.nc` | 252 × 252 × 95, log τ −8 … 1.4 | τ modes (default config) | `HSEMHS/scripts/inputs/make_tau_input.jl tau=multi3d`: T and B on MULTI3D's own vertical τ₅₀₀ |
| `tau252/input_eos_mu{1.0, 0.707_az0, 0.5_az0}.nc` | 252 × 252 × 95 | τ modes, μ = 1 and inclined | `make_tau_input.jl tau=eos`: τ₅₀₀ integrated along the rays with the EOS-table opacity |
| `tau252/input_logm_mu1.0.nc` | 252 × 252 × 76, log₁₀ m −4.9 … 2.6 (m in kg m⁻²) | logm modes (default config) | `HSEMHS/scripts/inputs/make_logm_input.py --multi3d`: m from the snapshot's ρ and top P |
| `input-mhs-logm.nc` | 504 × 504 × 76 | logm modes (earlier runs) | `make_logm_input.py` without `--multi3d` |

**τ-grid inputs** (10 Nov 2026). Every τ input is built by `make_tau_input.jl` together with its truth (`tau252/truth_*.h5`:
the snapshot's z, ln P, ln ρ, T on the same levels and rays), on the 252² columns and top 467 levels of the MULTI3D run
`/mn/stornext/d9/data/harshm/data/bifrost_data/en024048_hion/385` (`mesh`, `atm3d`; `H/tau500`). The run's columns are registered
against the netCDF by matching T (exactly one 2-fold subsampling, with flips or a swap, must agree to 1e-5; found: run
column (i, j) = netCDF (x = 2i, y = 2(251 − j) + 1)), and B, P, ρ are taken from the netCDF there. The former
`input-mhs-ltau.nc` was interpolated on an x/y-swapped MULTI3D τ (18 % rms error of T at τ = 1) and has been deleted, with
every result built on it (`reports/ltaucut`, the `out/modes` τ runs). Builds and results:
[`HSEMHS/reports/paper_252_2026-11-10`](HSEMHS/reports/paper_252_2026-11-10/README.md).

`make_hse_input.py` has hard-coded default paths (`--src`, `--out`) from the original machine and
a default crop `--zmin -0.5e6 --zmax 3e6`; it writes `x, y, z` (m), `temperature` (K), `B_x, B_y, B_z` (T) with units and
dimension scales, and the attributes `P_ref_Pa`, `gravity_m_s2`, `period_x_m`, `period_y_m`.

EOS table chain (the table `cache/eos_table_fullz.h5` is referenced by every mode config):

```sh
cd HSEMHS
julia --project=. -t 32 scripts/run.jl config/gate0_bifrost385_fullz.toml       # audit of the raw Bifrost cube → T, P envelope
julia --project=. -t 32 scripts/run.jl config/eos_table_bifrost385_fullz.toml    # builds cache/eos_table_fullz.h5 from that envelope
julia --project=. -t 120 scripts/run.jl config/eos_table_nlte.toml              # experimental, only for eos.model = "nlte": cache/eos_table_nlte.h5
```

The tables are not in git (249 MB and 1.7 GB, above GitHub's 100 MB file limit); the configs above rebuild them, and
`load_table` checks each table's sha256 of its arrays against the one stored in it. Reference builds:
`eos_table_fullz.h5` 1831 × 1402 nodes, sha256 `4e19ad6a…` (22 Oct 2026); `eos_table_nlte.h5`: nodes, sha256 and checks in
`HSEMHS/reports/gate1_table_nlte.md`, written by the build (≈ 18 min on 120 threads of a hyades node).

`eos.build_if_missing` exists in the schema but no code path builds the table automatically.

### Input contracts per mode

* **Height grid** (`column-hse-z`, `mhs-poisson-z`): `x`, `y`, `z` datasets (z strictly decreasing, x and y increasing),
  `temperature`, `B_x`, `B_y`, `B_z` with `units` attributes (m/km/cm/Mm; K; T/G) and `DIMENSION_LIST` dimension scales
  (netCDF4 style); h5py shape (x, y, z). Periodicity from the global attributes `periodic_x/_y` or `period_x_m/_y_m`.
  `P_ref = "from_input"` reads `P_ref_Pa`; `physics.g = "from_input"` reads `gravity_m_s2`.
* **τ grid** (τ modes): `log10tau500` (n_τ, increasing, top first), `x` (NX), `y` (NY), `temperature`, and the field,
  h5py shape (x, y, τ). The field is either `B_x`, `B_y`, `B_z` in the local frame or, as an inversion of off-centre
  profiles gives it, `B_los` (toward the observer), `B_perp` (≥ 0) and `B_azimuth` (units attribute `deg` or `rad`;
  counterclockwise on the sky from the image of +x; disambiguated), which the reader rotates to the local frame of
  `[view]` (`los_to_local`; output attribute `field_input`). Units: `x`, `y`, `B_los` and `B_perp` honour a `units`
  attribute; **T and B_x, B_y, B_z are read as K and T without conversion**, and the dataset names are fixed (`input.temperature`, `input.bx` … are not used by these modes).
  The code checks that log τ is non-decreasing and takes dx, dy from the first spacing; it assumes but does not verify
  strictly increasing, uniform coordinates. The file has no attributes, so set a numeric `physics.g`.
* **Column-mass grid** (logm modes): the τ-grid layout with `log10m` (n_m, increasing, top first) in place of
  `log10tau500`, spacing free. m is in kg m⁻² unless `log10m` has a `units` attribute `"g cm-2"` (+1 dex; 1 g cm⁻² =
  10 kg m⁻²; any other unit is refused). **A cgs axis without that attribute scales every pressure by 10 and is not
  detectable.** `gravity_m_s2` (file attribute) or a numeric `physics.g`. With μ < 1 the axis is m along the line of sight,
  m_LOS = m_vertical/μ, as τ in the τ modes; so P = μ g m_LOS = g m_vertical.
* **Full MHS** (`full-mhs-z`): the height-grid contract plus the attributes `P_ref_Pa`, `period_x_m`, `period_y_m`,
  `gravity_m_s2`; `full_mhs.run = "run"` requires the 504 × 504 horizontal grid of the production cube.

## Running

Work from `HSEMHS/` (relative paths in the configs resolve from the **process working directory**, not from the TOML
file; from the repository root `--project=.` would select the wrong environment):

```sh
cd HSEMHS
julia --project=. -t 1  scripts/run.jl config/modes/column-hse-z.toml                     # serial
julia --project=. -t 32 scripts/run.jl config/modes/mhs-poisson-ltau.toml                 # threads only
~/.julia/bin/mpiexecjl --project=. -n 4 julia --project=. -t 1  scripts/run.jl config/modes/mhs-poisson-z.toml    # MPI only
~/.julia/bin/mpiexecjl --project=. -n 4 julia --project=. -t 16 scripts/run.jl config/modes/column-hse-ltau.toml  # hybrid
```

Configs for all seven modes: [`HSEMHS/config/modes/`](HSEMHS/config/modes) (`column-hse-z.toml`, `column-hse-ltau.toml`,
`column-hse-logm.toml`, `mhs-poisson-z.toml`, `mhs-poisson-ltau.toml`, `mhs-poisson-logm.toml`, `full-mhs-z.toml`). `mpiexecjl` uses the MPI library MPI.jl was built
with; a system `mpiexec` is safe only if MPI.jl is configured for that same MPI (`MPIPreferences`).

**Ranks and threads.** `-n R` ranks, `-t T` Julia threads **per rank**; keep R × T at or below the cores you have on each
node (R/nodes ranks per node). MPI runs as `THREAD_FUNNELED`: all MPI calls are on the main task, outside threaded
loops. Columns are never split (no vertical decomposition); every rank owns at least two columns per decomposed axis; the
slab modes need NX/R ≥ 2.

| Mode | Decomposition | `[parallel] px, py` |
|---|---|---|
| `column-hse-z` | 2-D blocks | honoured (0 = `MPI.Dims_create`) |
| `column-hse-ltau`, `mhs-poisson-z`, `mhs-poisson-ltau` | x slabs, px = R, py = 1 (forced) | ignored |
| `full-mhs-z` | 2-D blocks chosen by `bif_problem` | ignored |

**Other thread controls.** BLAS: one thread by default (set by `scripts/run.jl`; the embedding API leaves it to the caller); `mhs-poisson-ltau` raises it to
`min(32, T)` for its solve and resets it to 1. FFTW: single-threaded plans, applied from Julia threads (FFTW's own
threading crashes under Julia 1.13). No global environment variable governs all kernels.

**Threads and layout (slab modes, since 25 Nov 2026).** Every loop over columns is threaded over all (y, x) columns of the
rank (`Slab.@cols`), as are the Poisson operator products, preconditioners and FFT transposes, so a rank with few x columns still
uses its threads. A hyades node has 8 NUMA domains, each with its own memory controller, and a rank's arrays live in one of them:
**run one rank per NUMA domain** (8 per node) with its threads on that domain's cores. `test/scripts/numa_bind.sh` pins rank r of
a node to domain r mod `NUMA_PER_NODE` (`mpiexec … numa_bind.sh julia …`). On one Zen 3 node, 8 ranks × 8 threads run
`mhs-poisson-ltau` at 252² (25 steps + polish 3) in 67 s instead of 631 s on 1 rank × 64 threads ([Measured
performance](#poisson-modes-after-the-threading-25-nov-2026)).

**Distributed operations (slab modes).** x-halo planes via `MPI.Sendrecv!`; global sums and dot products by `Allreduce`
(summation order differs with the rank count, so results agree to rounding, and iterative solvers can amplify that);
layer medians and quantiles are exact global order statistics (bisection on order-preserving integer keys, no gathering);
the FFT preconditioners use rfft along y, an `Alltoallv` transpose to y-wavenumber slabs, and an FFT along x.

**Output** is cooperative by default: rank 0 creates each file (datasets, attributes, metadata), then the ranks write
their hyperslabs in turn. This costs time on large outputs (the compressed column-HSE output takes minutes).

**Parallel HDF5** (`[output] parallel_hdf5 = true`, default `false`) has the ranks write the same hyperslabs at once with
collective MPI-IO. It is used only when **all** of these hold; otherwise the run falls back to cooperative output:
- the run has more than one rank;
- the HDF5 library has MPI-IO (`HDF5.has_parallel()`); the HDF5.jl artifact built against MPICH has it;
- the output directory is on a file system listed in `output.parallel_fs`, matched by its type in `/proc/self/mounts`.

The default list is `lustre`, `gpfs`, `beegfs`, `pvfs2`, `orangefs`, `panfs` and `wekafs`. NFS and StorNext (`cvfs`,
hyades' `/mn/stornext`) are not on it: MPI-IO has no driver for them, and a cooperative write once stalled on StorNext.

Rank 0 decides and broadcasts, so all ranks take the same path. The log states the path and the reason
(`output: parallel HDF5 (collective MPI-IO, file system lustre)` or `output: cooperative HDF5 (file system cvfs is not in
output.parallel_fs)`), and the output records it (attribute or meta `hdf5_io`). Rank 0 still creates every file alone, so
both paths give the same file: the multi-rank tests check every dataset of both writers on 2, 4 and 6 ranks.
`full-mhs-z` (its own writer in `scripts/m5_bifrost/`) stays cooperative.

Memory: the slab modes hold only their slab; `full-mhs-z` setup (`bif_setup.jl`) reads the **complete** raw input arrays
on every rank before distributing them.

**Multi-node over InfiniBand (hyades, site-specific).** MPI.jl's bundled MPICH (below) has no InfiniBand provider and runs over TCP,
which gave no gain across nodes. `test/scripts/poisson_scaling_ompi.sh` runs over InfiniBand: OpenMPI 5.0.8 built against the
nodes' UCX (`--with-ucx=/usr --without-hcoll`, plain `gcc`; loadgcc.sh's `CC=mpicc` links the hcoll OpenMPI), a Julia environment
whose MPI.jl uses it (`MPIPreferences` system binary; HDF5.jl on the system's serial libhdf5, because HDF5_jll's OpenMPI build loads
a second libmpi), `mpiexec --mca pml ucx`, one rank per NUMA domain. Details and timings:
`HSEMHS/reports/poisson_parallel.md`.

**Multi-node on hyades with MPICH over TCP (site-specific, not portable).** Used for the timings of October below; depends on files outside the
repository (`~/.julia/bin/mhs_rank.sh`, `~/.julia/bin/ssh_bash_launcher`, a node-local Julia in `/tmp/julia-1.13.1`):

```sh
export PATH=/tmp/julia-1.13.1/bin:$HOME/.julia/bin:$PATH
printf "hyades4:2\nhyades5:2\nhyades15:2\nhyades21:2\n" > hosts
mpiexecjl --project=. -launcher ssh -launcher-exec $HOME/.julia/bin/ssh_bash_launcher -f hosts -n 8 \
    mhs_rank.sh julia --project=. -t 32 scripts/run.jl config/modes/mhs-poisson-ltau.toml
```

`mhs_rank.sh` sets `FI_PROVIDER=tcp` and `FI_TCP_IFACE` to the node's IPoIB (`ib*`) interface (the default libfabric
choice fails in `MPI_Init`) and puts the node-local Julia first on `PATH` (concurrent start-up from the shared filesystem
failed with "failed to map segment"). `ssh_bash_launcher` runs the remote command through bash because the login shell is
zsh. Only nodes with an `ib*` interface work.

## Configuration

Every key and its default is declared in [`HSEMHS/src/Config.jl`](HSEMHS/src/Config.jl) (`CONFIG_SCHEMA`); unknown
sections or keys are rejected. Keys used per mode:

| Mode | Honoured | Notes |
|---|---|---|
| `column-hse-z` | `[input]` (names, `crop_z_m`), `physics.g`, `[eos]`, `[column_hse]`, `[tau]`, `[view]`, `[parallel]`, `output.{compression, parallel_hdf5, parallel_fs}`, `run.overwrite` | `[view]` changes τ only ([Viewing angle](#viewing-angle)) |
| `mhs-poisson-z` | as `column-hse-z` except `[parallel]` and `output.compression`; plus `output.{parallel_hdf5, parallel_fs}`, `poisson.{z_cut_m, max_steps, rtol, n_consec, cg_tol, cg_maxit, anchor_w}` | output uncompressed; `[view]` changes τ only |
| `column-hse-ltau` | `input.{file, x, y}`, `physics.g`, `eos.{table_file, pf_file, model, nlte_table_file}`, `tau_grid.align`, `[view]`, `output.{parallel_hdf5, parallel_fs}`, `run.overwrite` | other `[input]` keys ignored |
| `mhs-poisson-ltau` | as `column-hse-ltau`, plus `poisson.{logtau_cut, cut_frame, max_steps, stop, gn_tol, gn_consec, rtol, n_consec, cg_tol, cg_maxit, dc_cap_m, lm_mu0, lm, forcing, cg_cap, eta_min, eta_max, precond, klow, damping}` and `[view]` | solver settings: [Viewing angle](#viewing-angle) |
| `column-hse-logm` | as `column-hse-ltau` | `align = "none"`: z = 0 at log₁₀ m = 0 per column before the gauge |
| `mhs-poisson-logm` | as `mhs-poisson-ltau`, with `poisson.logm_cut` (default −0.5, the Bifrost median m at log τ = −4) in place of `logtau_cut` | `cut_frame = "vertical"`: log₁₀ m_LOS = `logm_cut` − log₁₀ μ |
| `full-mhs-z` | `input.file`, `eos.{table_file, model, nlte_table_file}` (the table path only), `run.output` (a **directory**), `full_mhs.*` | everything else is not forwarded: `physics.g`, `[column_hse]`, `[mhs]`, `[parallel]`, `[tau]`, `[output]`, `run.overwrite`, input dataset names; P_ref and g come from the file attributes |

`full-mhs-z` runs the older M5 driver: `scripts/run.jl` validates the config, exports `MHS_INPUT`, `MHS_EOS_TABLE`,
`MHS_SIGMA_REL`, `MHS_TRUST`, `MHS_STOP`, `MHS_PHI_RTOL` (read as constants when the driver is included), includes
`m5h_fullres.jl` and calls its `main`. That is why this mode cannot go through `run_config`. Run directly,
`m5h_fullres.jl` has different defaults (5 % relative σ, trust region, height stop: the M5h configuration); the mode
config defaults are the M5i choice (uniform 5 G, line search, Φ stop).

## Viewing angle

`[view]` (or `ViewOptions` in the embedding API) sets the line of sight: `mu` = cos θ (0 < μ ≤ 1), `azimuth_deg` = φ
from +x toward +y, `geometry` = `plane_parallel` (default) or `inclined`. All six fixed-B modes take it. `full-mhs-z`
rejects μ ≠ 1, because its τ is vertical (`TAU_MU = 1`). Design: `design/tau/VIEWING_ANGLE_DESIGN.md`.

**Height modes** (`column-hse-z`, `mhs-poisson-z`). On a height grid the atmosphere is already placed in the local solar
frame, so the view changes **only the optical depth**: `tau500`/`logtau500` and z(τ = 1). P, ρ and χ₅₀₀ do not depend
on it.
* `plane_parallel`: τ_LOS = τ_vertical/μ in each column.
* `inclined`: τ along the slanted rays through the cube (`src/ViewTau.jl`):
  1. χ on each level is shifted to the footprint grid by periodic bilinear interpolation;
  2. each footprint column is integrated with path length dz/μ and the same top closure;
  3. τ is shifted back to the grid points.

  z(τ = 1) is reported on the footprints, where each ray meets the footprint grid. Heights are those of the input grid,
  not gauged.
* There is no extra input contract. This is the route for an off-centre view of a simulation cube.
* **Checked on the 504² × 177 Bifrost cube** (2 Nov 2026):
  * P, ρ and χ₅₀₀ were bitwise identical for μ = 1, 0.5 plane-parallel and 0.5 inclined, in both modes.
  * Plane-parallel τ was exactly 2 × the vertical τ.
  * An independent re-implementation of the inclined method reproduced τ to 4e-13 and z(τ = 1) to 1e-10 m.
  * z(τ = 1) median: 63.5 km (μ = 1), 103.1 km (0.5 plane-parallel), 103.3 km (0.5 inclined); std 37.6, 35.0, 31.3 km.
  * Report: `HSEMHS/reports/viewing_z_2026-11-02/`; outputs in
    `/mn/stornext/d9/data/harshm/data/hsemhs/out/viewing_z_2026-11-02/`; check script `HSEMHS/scripts/viewing/check_zview.py`.

**τ-grid input contract (μ < 1; the column-mass modes the same, with log₁₀ m_LOS).** One line of sight per pixel: T and B on a common log₁₀ τ_LOS axis (what an inversion of
off-centre Stokes profiles returns), on a **regular, deprojected footprint grid** in the local solar frame (x, y in metres;
dx, dy are footprint spacings: a sky pixel p becomes p perpendicular to the tilt and p/μ along it; with image axes along
and across the tilt and μ nearly constant the image grid is already regular, and only a rotated or very large field of view
needs interpolating). B is B_x, B_y, B_z in the local frame, or B_los, B_perp, B_azimuth in the observer's frame, which the
reader rotates (see the τ-grid input contract above); either way disambiguated. The footprint is where the ray meets the
gauge surface mean z(τ_LOS = 1) = 0. μ = 1 is exactly the vertical view
(bitwise, any geometry).

**Geometries.** `plane_parallel`: every column vertical, τ_LOS = τ_vertical/μ (the RH 1.5-D convention).
`inclined`: the nodes of a ray sit at x = ξ + t_x z, y = η + t_y z with t = tan θ (cos φ, sin φ).

**`column-hse-ltau`** balances each line of sight on its own (d ln P/d ln τ_LOS = μ g τ ρ/(χ P), heights vertical). An
inclined input gives exactly the plane-parallel result: no horizontal force balance is claimed. About 1 min for the
504² × 95 cube on one node.

**`mhs-poisson-ltau`** solves the force balance with the slanted geometry below the cut. `poisson.cut_frame = "vertical"`
(default) puts the cut at the vertical depth log₁₀ τ = `logtau_cut` (log₁₀ τ_LOS = `logtau_cut` − log₁₀ μ); `"los"` on
the line-of-sight axis.

**Solver settings** (`[poisson]`, `PoissonTauOptions`). Configured defaults (what a config without these keys runs):

| key | default | meaning |
|---|---|---|
| `max_steps` | 25 (0 in a config = this default) | outer Gauss–Newton steps |
| `stop`, `gn_tol`, `gn_consec` | `gn`, 1e-3, 2 | stopping rule (see below) |
| `lm` | `alpha` | damping update: `alpha` (from the step scale), `gain` (gain ratio), `fixed` |
| `forcing` | `fixed` | CG accuracy: `fixed` (`cg_tol` 1e-3, `cg_maxit` 80) or `ew` (Eisenstat–Walker η ∈ [`eta_min`, `eta_max`] = [0.005, 0.1], at most `cg_cap` = 200 iterations) |
| `precond` | `fourier` | `fourier` (layer-median Fourier modes), `block` (exact column blocks), `hybrid`, or `switch` (Fourier until a CG solve ends at its iteration limit, column blocks after) |
| `dc_cap_m` (`du_cap`: embedding only) | 3e5 m, 2 | largest change per step of a column height / of ln P (whole-step scaling) |

The **benchmark settings** of the result table below ("D2") are `lm = "gain"`, `forcing = "ew"`, `cg_cap = 200`, with
`precond = "fourier"` (baseline) or `"switch"`; they are not the configured defaults. `switch` is opt-in: 1.9–4× faster
for the same 25-step budget on the Bifrost cube, about +1.5 GB per rank. Example (`config/modes/mhs-poisson-ltau.toml`):

```toml
[view]
mu = 0.3
azimuth_deg = 0.0
geometry = "inclined"
[poisson]
logtau_cut = -4.0
lm = "gain"
forcing = "ew"
precond = "switch"
```

**Embedding** (`prepare_embedded(comm, :mhs_poisson_ltau; …, poisson = PoissonTauOptions(…), view = ViewOptions(…))`,
then `solve_embedded!(ws, lnT, Bx, By, Bz; start = :column_hse | :previous)`): the status carries the stop reason,
`stats["work"]` (operator and preconditioner products, CG iterations, abnormal CG exits, `switch_step`, seconds),
`stats["stop_check"]` (qualification outcome and interval), `stats["roundoff"]`, `stats["gn_decrement_source"]`. A warm
start (`:previous`) restarts the preconditioner policy (with `switch` it can change to blocks at its first capped solve),
and takes the objective's weights from its own start, so warm and cold solves of the same cube minimise slightly
different objectives. On the Bifrost cube the warm start gave no saving (table below).

## A given electron density

Column modes on the height and τ grids, embedded only: `solve_embedded!(ws, lnT, ...; lnne)` takes nₑ as the truth. At every level P is the pressure at which the EOS gives that nₑ at that T (`lnP_from_lnne`), and ρ and χ₅₀₀ follow; there is no hydrostatic integration and B and the alignment are not used. On the height grid τ₅₀₀ is integrated as usual. On the τ grid z = ∫ μ dτ/χ₅₀₀, gauged to mean z(τ = 1) = 0, so the τ axis must fit that nₑ. `res.ne` is the given nₑ, `status.stats["ne_given"]` records the choice, and a level no EOS state reaches fails as `:eos_out_of_envelope`. With the LTE EOS, where nₑ is far from LTE the derived P and ρ differ from the atmosphere's true values; the NLTE EOS (next section) assumes the median NLTE ionization of the Bifrost hion runs instead, and nₑ need not be monotonic in P there, which `lnP_from_lnne` assumes.

## NLTE equation of state (experimental)

**Status: experimental, off by default.** Every mode uses the LTE Wittmann EOS (`eos.model = "lte"`) unless a config sets

```toml
[eos]
model = "nlte"                                   # experimental; default "lte"
nlte_table_file = "cache/eos_table_nlte.h5"      # default; build it first (EOS chain above, ≈ 20 min on 120 threads)
```

With `"nlte"` every mode uses `eos.nlte_table_file` in place of `eos.table_file`; a table of the other model is rejected
(`load_table(…; model)`). `full-mhs-z` only receives that table path, without the model check, and has not been run with the
NLTE table. Embedding callers pass the table and, optionally, `prepare_embedded(…; eos_model = "nlte")`, which
checks it; `eos_model(table)` reports it. Setting `model = "lte"` explicitly leaves the config hash unchanged, so results
of earlier runs stay comparable. It is experimental because:
- the correction comes from two Bifrost setups, not from the Sun;
- it is a per-cell median with a 0.2–0.3 dex floor in nₑ;
- it has been tested only on the method paper's cases (below).

**When to use it: with a τ axis consistent with NLTE opacities.** That means the NLTE table's χ500
(`scripts/inputs/make_tau_input.jl … table=cache/eos_table_nlte.h5`) or an NLTE radiative-transfer τ500 such as MULTI3D's.
On τ integrated from the LTE table, P and ρ come out 1.6–1.8× worse than with LTE. The column-mass modes don't use τ, and
there the two models agree.

**Paper cases** (`HSEMHS/reports/paper_252_nlte_2026-11-13`; every run converged):

| μ = 1 case | EOS | MHS steps | z(τ=1) rms | ΔlnP solved / above cut | Δlog nₑ solved / above cut |
|---|---|---|---|---|---|
| own τ (LTE χ500) | LTE | 16 | 22.6 km | 0.073 / 0.45 | 0.063 / 0.52 dex |
| NLTE-built τ | NLTE | 7 | 22.5 km | 0.073 / 0.62 | 0.045 / 0.28 dex |
| MULTI3D τ | LTE | 8 | 22.9 km | 0.116 / 1.55 | 0.037 / 0.51 dex |
| MULTI3D τ | NLTE | 8 | 22.8 km | 0.126 / 0.92 | 0.026 / 0.21 dex |

On a consistent τ, the NLTE EOS keeps z(τ=1) and the solved-layer P and ρ within 10 % of LTE. It improves nₑ by 20–40 % in
the solved layers and by ≈ 2× above the cut. The magnetic depression comes out 2–5 km shallower.

**The model.** In the chromosphere hydrogen is not ionized as Saha predicts at the local T and nₑ: its ionization relaxes over
10²–10³ s, so gas recently heated by a shock is under-ionized and cooling gas over-ionized. From non-equilibrium hydrogen
(hion) Bifrost runs, WittBifrostEOS's `scripts/make_nlte_correction.py` takes, in every cell,
D = log₁₀(n_p/n_HI)_sim − log₁₀(n_p/n_HI)_Saha(T, pₑ,sim), its median per (log₁₀ T, log₁₀ P) bin (0.01 × 0.02 dex) per run,
averages the runs with equal weight and smooths it (Gaussian, 0.02 dex in T, 0.24 dex in P). The solvers change P at fixed
T, so D is then limited to a slope of 2 per dex of P (the upper envelope of |D|, each sign separately): bin medians jump where
a bin mixes dense near-LTE gas with dilute shocked gas, and an unlimited D sent MHS solves off those cliffs. Beyond the runs'
pressures D decays to 0 at that slope inside the grid (10⁻¹² … 10⁸ Pa); above 10^4.4 … 10^4.6 K it is tapered to 0. Measured against Saha at the run's own nₑ, D is free of the abundance differences between Bifrost and Wittmann; it
is ≈ 0 in the photosphere, +2 to +9 dex in cool (3–5 kK) chromospheric gas and −3 to −7 dex in warm (8–25 kK) gas. The NLTE
EOS (WittBifrostEOS's `src/NLTE.jl`) is the hot-branch solver with the hydrogen Saha ratio p(H⁺)/p(H) multiplied by 10^D at the
self-consistent pₑ; helium, the metals, H⁻ and H₂ stay LTE at that pₑ, so ρ, nₑ and χ₅₀₀ are mutually consistent. In
χ₅₀₀, H⁻, Rayleigh and H₂⁺ use the NLTE neutral hydrogen, but hydrogen's bound-free opacity (Paschen and higher at 500 nm)
puts the excited levels in Saha with the NLTE n_p and nₑ (Boltzmann from n_HI × 10^dH): in the hion runs those levels stay
within 0.05 dex of that in cool gas, while the ground state departs by 10⁻¹·⁵ … 10⁶. Against Multi3D's τ500 of snapshot 385
(which reads the run's level populations), χ₅₀₀ of the NLTE model is within ±0.2 dex (median) in every T, P bin; the LTE
model is 1–2 dex low in cool chromospheric gas, and excited levels by Boltzmann from the NLTE ground state are 1.4–1.7 dex
high in 8–25 kK gas. Where D = 0 the model is the LTE model exactly. NLTE tables store ln n_HI and ln n_p as well
(`hydrogen(table, ln T, ln P)`).

**Data.** WittBifrostEOS's `data/nlte/nlte_hion_correction.h5` (`eos.nlte_correction` by default; in git, sha256 86248e8a…): en024048_hion snapshots 500, 600, 700 (24 Mm box, 48 km)
and ch012012_hion snapshots 900, 930, 960 (12 Mm box, 12 km), `/mn/stornext/d21/RoCS/matsc/3d/run`. The two runs used
different hydrogen atoms and code versions (en: `H_6.atom.ccpol`, Lyα in radiative equilibrium, 2013; ch: `h_6.atom` with
Lyα from GENRAD and EUV photoionization, 2023); their per-run tables (`D_<run>` in the file) differ by ≈ 1 dex in places,
which is the model uncertainty of this correction at least.

**Checks** (`test/test_nlte.jl`; held-out snapshots en 650 and ch 945, cells at their own T and P). A zero correction
reproduces the LTE model bit for bit; the NLTE solution satisfies n_p/n_HI = Saha × 10^dH to 5e-15. rms log₁₀(EOS/simulation):

| z [Mm] | nₑ LTE → NLTE (en) | nₑ LTE → NLTE (ch) | ρ LTE → NLTE (en) | ρ LTE → NLTE (ch) |
|---|---|---|---|---|
| 0.3–0.6 | 0.062 → 0.059 | 0.159 → 0.078 | 0.005 → 0.005 | 0.006 → 0.006 |
| 0.6–1.0 | 0.549 → 0.324 | 1.147 → 0.293 | 0.008 → 0.005 | 0.016 → 0.007 |
| 1.0–1.5 | 1.088 → 0.440 | 1.910 → 0.341 | 0.069 → 0.024 | 0.061 → 0.016 |
| 1.5–2.0 | 0.797 → 0.270 | 1.924 → 0.286 | 0.117 → 0.047 | 0.098 → 0.037 |
| 2.0–3.0 | 0.306 → 0.116 | 1.165 → 0.170 | 0.060 → 0.032 | 0.088 → 0.040 |

**What it is not.** A per-cell median: two cells with the same T and P differ in the simulations by ≈ 0.2–0.3 dex in nₑ in the
chromosphere (their histories differ), and no quantity of a single snapshot (column profiles, neighbourhood, velocity,
field) predicts that scatter. Above the taper (≳ 25 kK) n_HI stays LTE and is off by 2–3 dex in the simulations' hot gas;
nₑ there is not affected. The correction is that of two Bifrost setups, not of the Sun.

## Adjoint of the embedded equilibrium

Every embedded mode has an adjoint: the cotangents of a solve's outputs pulled back to its inputs (ln T and the cell-centred
B), at a cost that does not depend on how many inputs a caller varies. Design and decisions: `design/adjoint/`; results:
`HSEMHS/reports/adjoint_phase1-3.md`, `adjoint_phase4-6.md`.

```julia
res = solve_embedded!(ws, lnT, Bx, By, Bz; record = true)      # keeps what the adjoint needs; any later solve ends it
bar = EquilibriumCotangent(ws)                                 # zeros on this rank's slab, (vertical, y, x)
bar.rho .= …; bar.Pgas .= …; bar.z .= …                        # any of Pgas, lnP, rho, ne, chi500, tau500, logtau500, z
adj = adjoint_embedded!(ws, bar)                               # collective; the record is kept, so several cotangents work
adj.lnT, adj.Bx, adj.By, adj.Bz                                # ∂ℓ/∂ln T and ∂ℓ/∂B on the slab
adj.status                                                     # :exact or :stationary; details in adj.info
tan = tangent_embedded!(ws, dlnT; Bx = dBx, By = dBy, Bz = dBz)  # the forward derivative (column modes on τ and mass axes)
adjoint_embedded!(ws, bar; out = adj); tangent_embedded!(ws, dlnT; out = tan)   # into the arrays of an earlier call
```

* **Allocations.** A workspace keeps the buffers its solves, records, adjoints and tangents use (the input copy, the
  record, the per-chunk scratch of the column loops, the residual-gradient sets of the Poisson Newton products), so once
  warmed up the column modes allocate nothing that grows with the slab: with the references fixed, a column-hse-ltau solve
  allocates 3 kB on one thread and 13 kB on eight (the task launches), the same on 11 × 12 and 24 × 18 columns, and the
  adjoint and tangent the same with `out` (`test_adjoint.jl` checks it). The results they return are new arrays unless
  `out` is given; `ws.res` is a workspace buffer, as before (`snapshot` keeps one). The median alignment reference and
  layer scales gather values for their medians at every solve. The Poisson modes allocate per call and per thread (the
  threaded kernels' task launches, a few thousand per solve; the column-block preconditioner per Gauss–Newton step).
  Threaded loops compile their bodies on the calling task first (`Slab.compile_body!`): compiled by several threads at
  once, Julia 1.12 at times kept them dynamic, boxing every column's arguments for the rest of the session.

* **Column modes** (`:exact`): the derivative of the computation the solve made, with its discrete choices (RK4 substep
  counts, table cells, τ top-closure branch, alignment level and median column, interpolation brackets) fixed. The Heun
  steps of the τ and mass axes are differentiated through their state-dependent lengths; the τ-hydrostatic top closure by
  the implicit function theorem. Agrees with finite differences of the solver to 3e-10…3e-8. `tangent_embedded!` (τ and
  mass axes) is the same derivative forward: it agrees with the adjoint to 1e-12 and with finite differences to 1e-9 in
  ln T directions; in B directions z (~1e8 m) moves by ~0.1 m, so finite differences of z are round-off limited (~1e-7/h).
* **The alignment reference.** With `align = "ptot"` every column is shifted so that its total pressure equals one
  reference at one height. By default that is the median bottom total pressure of each solve, and the derivatives take
  the median's derivative as that of the middle column. Over many columns the median is not differentiable at the scale
  of a solver step: the columns reorder around it, it moves with the columns near it, and every column's height moves
  with it. On a 252² inversion map this made the height derivative wrong by 93% in every column for 1 K steps (and the
  derivatives of everything computed from the heights with it); on a 64² test map the median's slope already has the
  wrong sign for 1.5 K steps. A solve that is differentiated across trials should fix the reference: `ColumnTauOptions(align_reference
  = lnP)` (ln Pa), or `set_alignment_reference!(ws, alignment_reference(ws))` after a first solve. Its derivative is then
  zero and the other columns no longer move with any one column. The record keeps the reference its solve used.
* **The Poisson weights' layer scales.** Φ weights each layer by its median scale height P/(ρg) (and, on the τ and mass
  axes, the median height step) of the start, with the same median-column derivative. `set_layer_scales!(ws,
  layer_scales(ws))` after a first solve fixes them for later solves (`layer_scales(ws)`: those the last Poisson solve used),
  and the adjoint then takes the weights as constants.
* **Poisson modes**: the implicit-function derivative of the stationary point of Φ, with the exact Hessian (Hessian–vector
  products by differences of the exact gradient), the start-dependent weights through their layer medians, the hydrostatic
  continuation (height grid) or the fixed part above the cut and the gauge (τ and mass axes), and the column-HSE start.
  Directions in which Φ does not change hold their start value and pass through to it: on the height grid the anchor-cell
  mean of ln P (a constraint); on the τ and mass axes the uniform shift of the cut heights (removed by the gauge) and the
  Nyquist modes of the centred horizontal differences. `adj.status` is `:stationary` when one undamped Newton step from the
  returned state predicts a relative decrease of Φ ≤ `stationary_tol` (1e-6; `adj.info["newton_decrement"]`).
* **`polish = n`** (`PoissonZOptions`, `PoissonTauOptions`, default 0; embedding API only, not a `[poisson]` key): up to n Newton steps with the exact
  Hessian after the Gauss–Newton solve. The Gauss–Newton solves damp every step, and their own decrement is measured
  with that damping, so a slow direction can remain far from stationary while the decrement is small: on the 11 × 12
  height-grid fixture 1000 steps were not enough, while 30 steps and 4 Newton steps reach a decrement of 1e-25. With
  polish the returned state is the one the adjoint differentiates (agreement 1.3e-9…1.3e-7). Without it the adjoint of
  the default mhs-poisson-z settings was wrong by up to 177%, with the wrong sign for some cotangents.
* **A Poisson solve short of its stationary point is refused.** `adj.status` is `:not_stationary` when the returned state
  is not stationary or the adjoint's own CG solve ended abnormally (an indefinite Hessian, or its iteration limit with a
  relative residual above 1e-6); `on_not_stationary` then decides: `:error` (default: `adjoint_embedded!` throws),
  `:warn`, or `:ignore` (diagnostics only). The τ and mass-axis options that change Φ (`horiz_weight ≠ 1`, `lnp_bound`,
  `cut_dlnp`) are refused outright: the adjoint differentiates Φ without them.
* Keywords of `adjoint_embedded!`: `on_not_stationary` (`:error`), `cg_tol` (1e-10), `cg_maxit` (1000), `gauss_newton`
  (false: the Gauss–Newton Hessian instead, for comparison), `stationary_tol` (1e-6). A solve with a given nₑ (`lnne`) is
  forward only and has no adjoint.

## Stopping, status and what "finished" means

**Stopping policy: relative change of the objective Φ only.** Heights (z(τ=1), column offsets) are computed and logged as
diagnostics but do not stop any mode in its documented configuration.

| Mode | Rule | Limits |
|---|---|---|
| `column-hse-z`, `column-hse-ltau` | none (direct integration) | — |
| `mhs-poisson-z` | (Φ_prev − Φ_new)/Φ_prev < `rtol` (1e-4) on `n_consec` (3) consecutive accepted steps | `max_steps` (100); stops early if no decrease is found along a step |
| `mhs-poisson-ltau` | `stop = "gn"` (default): the predicted relative decrease of a Gauss–Newton step < `gn_tol` (1e-3) on `gn_consec` (2) steps, then **qualified** at the returned state: an interval [L, U] for the regularised decrement must lie below `gn_tol` (`stop_check`, solved with the column-block preconditioner); `stop = "phi"`: the rule above | `max_steps` (25); stops if no damping level gives a decrease (`no_descent`, or `domain_limited` at the EOS-table edge); an undecided qualification ends `unresolved` |
| `full-mhs-z` | \|Φ_prev − Φ_new\|/Φ_new < `phi_rtol` (1e-6) on 3 consecutive accepted steps | wall time, `STOP` file, line-search failure (30 halvings); `stop = "dz"` (height) is a retained historical option |

Each linear solve has its own PCG tolerance and iteration cap; reaching the cap does not stop the outer iteration.

**Exit status.** `scripts/run.jl` / `run_config` exit 0 for `converged`, 2 for a valid but unconverged result
(`max_iter`, `stalled`), 3 for an invalid result (EOS failure, non-finite, non-positive or folded fields: logged, **no
output written**), 4 for invalid input. The `column-hse-ltau`, `mhs-poisson-ltau` and `mhs-poisson-z` drivers return
their solver's status; the τ-grid output records it (attributes `status`, `stop_reason`, `qual_outcome`, `qual_lower`,
`qual_upper`, `gn_decrement`, `gn_decrement_source`, `roundoff`, `phi_floor`, `work_*`, `solve_seconds`, `ranks`,
`threads`). `scripts/run.jl` still returns 0 after the full driver (`full-mhs-z`) returns; it logs `solver returned:
<status> (<reason>)`. A `max_iter` atmosphere is valid (every check passed) but **not converged**: process success,
physical validity and numerical convergence are three different statements.

*Migration (29 Oct 2026, `solver-time`):* these three drivers used to exit 0 whatever their termination. A caller that
treats any non-zero exit as failure (`set -e`, `cmd && next`) now stops on a valid budget-limited run; one that keeps
such output must accept 2 explicitly, and should still treat 3 and 4 as failures:

```sh
julia --project=. -t 32 scripts/run.jl run.toml; rc=$?
case $rc in
  0) echo "converged" ;;
  2) echo "valid, not converged: see the status attributes of the output" ;;
  *) echo "failed ($rc)"; exit $rc ;;
esac
```

**Output and invalid runs.** With `run.overwrite = true` an invalid rerun does not delete or replace a file already at
`run.output` (an earlier run's): it logs that the file was not replaced and writes `<output>.failed.txt` (status, reason,
messages, config, time) beside it; a later valid run there removes that record. Prefer a distinct output path per run.

**The decrement diagnostics.** The stop qualification's outcome and interval [`qual_lower`, `qual_upper`] are the
authoritative statement about `gn_tol`. `gn_decrement` is always a computed estimate (bᵀx/Φ of an inexact solve), and
`gn_decrement_source` says from where: `stop_check_<outcome>` at the returned state, `final_solve_converged` (the solve
met its residual tolerance, which is not an error bound on the decrement), `final_solve_maxit` or an abnormal PCG exit (a
rougher estimate), or `not_evaluated` (EOS failure, or a start accepted at round-off or within `rms_atol`, where
`gn_decrement` and `grad_norm` are a conventional 0, not computed). Even a met Φ rule does not certify small force residuals, stationarity or data
fidelity. After a run check: the stop line; the residual per band/layer in the log or output; for `full-mhs-z` the data
term and the largest field deviations in `history.csv`; and z(τ=1) and the pressure change for plausibility.

**full-mhs-z run directory:** `history.csv` (one row per accepted step: Φ and its terms, z(τ=1) change, residual and
data statistics, step data), `candidates.csv` (every trial), `init.h5`, checkpoints `atmosphere_A.h5`/`atmosphere_B.h5`
(alternating, every `ckpt_hours`), `atmosphere_final.h5`, `ztau1/`. Creating a file `STOP` in the directory stops it at
the next candidate (after a save). `full_mhs.run = "smoke"` runs every code path on a 42 × 42 grid (every second level).
**Restart** (`full_mhs.restart = <file>`) works with another rank count; it checks the grid and the recomputed z(τ=1) map,
not that input, EOS, σ or solver settings are the same: a changed setting is a new experiment. The driver writes into an
existing directory regardless of `run.overwrite`; use a fresh directory per run.

## Outputs

| Mode | Groups and datasets | Array order |
|---|---|---|
| `column-hse-z` | `/input` (copies), `/output/{Pgas, rho, ne, Pe, nH_total, mu_bar, colmass, colmass_trap, chi500, tau500, logtau500}`, `/diagnostics/{R_x, R_y, R_z, eos_status, column_status, tau_top_method, rk_max_substeps, z_tau500_1, layer tables, z}`, `/meta` | h5py (x, y, z), as the input |
| `mhs-poisson-z` | `/atmosphere/{Pgas, rho, T, tau500, Bx_centre, By_centre, Bz_centre, Pgas_column_hse, z_tau1_m}`, `/coords/{x_m, y_m, z_m}` | h5py (z, y, x) |
| `column-hse-ltau`, `mhs-poisson-ltau` | `/tau_grid/{logtau500, z_m, Pgas, rho, T, Bx, By, Bz, z_tau1_m}`, `/coords/{x_m, y_m}` | h5py (τ, y, x) |
| `column-hse-logm`, `mhs-poisson-logm` | `/mass_grid/{log10m, z_m, Pgas, rho, T, Bx, By, Bz, logtau500, z_tau1_m}`, `/coords/{x_m, y_m}`; `log10m` is the axis in kg m⁻² (also for a cgs input), `logtau500` a field | h5py (m, y, x) |
| `full-mhs-z` | checkpoints and final file: `/atmosphere/{Pgas, T, rho, Bx_xface, By_yface, Bz_zface, Bx_centre, By_centre, Bz_centre, tau500, z_tau1_m, z_tau1_flag}`, `/solver/{x1…x5, ulo}` (restart state), run attributes | h5py (z, y, x) |

## Tests

```sh
cd HSEMHS
HSEMHS_PYTHON=$(which python3) julia --project=. -t 16 test/runtests.jl
```

The Python oracle (`oracles/python/`, needs `numpy`, `h5py`) generates fixtures; `HSEMHS_PYTHON` selects the
interpreter. The suite covers units/config, operators, parallel infrastructure, the reader and writer, the EOS (Gates 1–2,
including bitwise thread/rank invariance of column HSE), staggered MHS gradients and invariance, Gate C synthetic tests
and the M5 solver tests, and runs `test/mpi/mpi_tests.jl` on 2, 4 and 6 ranks via `MPI.mpiexec`.
`HSEMHS_SKIP_MPI=1` skips the multi-rank part (reduced coverage, not MPI validation). The column-mass modes are tested by
`test_logm.jl` (P = μ g m, ∫ρ dz = Δm, isothermal scale height, convergence to the τ axis, viewing angle, Jacobian, solve,
file input and units) and `mpi_view.jl`. The other fixed-B modes are tested
through the embedding API (`test_embedded.jl`: interface parity with the standalone drivers, validation, status, CLI exit
codes in process and as a subprocess, invalid reruns, allocations), the τ-grid solver and viewing angle by `test_view.jl` (μ = 1 bitwise, plane-parallel shift,
inclined Jacobians, column HSE at angles), `test_block.jl` (preconditioners, PCG outcomes, stop qualification,
round-off acceptance, `switch`) and `test_warm.jl`; multi-rank by `test/mpi/mpi_embedded.jl` and `test/mpi/mpi_view.jl`
(run them as `mpiexecjl -n R julia --project=. -t 2 test/mpi/<file>.jl`, R = 2, 3, 4). Status on `solver-time`
(29 Oct 2026): block 116, warm 47, view 133, embedded 103 (hyades18 and hyades20), units/config 18; MPI suites pass on 2, 3, 4 ranks.
The adjoint (`test_adjoint.jl`, `test/mpi/mpi_adjoint.jl` on 2 and 3 ranks; `test/run_adjoint.jl` alone) is checked against
finite differences of `solve_embedded!` for every mode and option; `bash test/scripts/adjoint_parallel.sh` spreads its
groups over hyades nodes (about 8 minutes for all of them).

## Measured performance

Not fresh validation: timings of single runs, with their code state. Logs are on hyades in
`/mn/stornext/d9/data/harshm/data/hsemhs/out/modes/` (`<mode>.log`, `run_all.sh`) and
`…/out/modes_test/`. Multi-node runs used 4 nodes (hyades4, 5, 15, 21), 8 ranks × 32 threads.

| Date / commit | Mode | Input | Layout | Wall | Termination |
|---|---|---|---|---|---|
| 24 Oct / 13666b7 | `column-hse-ltau` | input-mhs-ltau.nc (spacing from the then `input.dx_m`) | 8 × 32 | 95 s | direct |
| 24 Oct / 13666b7 | `mhs-poisson-ltau` | same | 8 × 32 | 8.3 min | 17 steps, previous single-step rule |
| 24 Oct / 13666b7 | `column-hse-z` | input-mhs-hse.nc | 8 × 32 | 5.3 min (13 s compute, rest compressed output) | direct |
| 24 Oct / 13666b7 | `mhs-poisson-z` | input-mhs-hse.nc, z_cut 1 Mm | 8 × 32 | 4.7 min | step limit (then 60), ΔΦ/Φ 1.8e-4 per step |
| 24 Oct / b96bb4e | `mhs-poisson-ltau` (script) | input-mhs-ltau.nc | 1 × 96 | 14 min | 17 steps |
| 24 Oct / 0dad96a | `full-mhs-z` smoke | input-mhs-hse-fullz.nc (42 × 42 × 249) | 4 × 8, one node | 97 s | 3 accepted (smoke) |
| 22–23 Oct / c96a922 | M5i (`full-mhs-z` settings) | input-mhs-hse-fullz.nc | 24 × 16 | stopped on request | 112 accepted, Φ 7.88e3 |

The table above predates the viewing angle and the qualified stop rule; current τ-grid numbers follow.

### Release result table (τ-grid modes, 29 Oct 2026)

Branch `solver-time`; full Bifrost cube 504² × 95 (`out/view/input_mu*_az*.nc`), vertical-depth cut −4, vertical
balance, 25 steps, gn_tol 1e-3, D2 benchmark settings; production CLI; one hyades node, 3 ranks × 32 threads; time =
process wall time; memory = peak per rank. Details: `design/tau/SOLVER_TIME_DESIGN.md` §6.14; scripts
`HSEMHS/scripts/delivery/`; logs on hyades in `/mn/stornext/d9/data/harshm/data/hsemhs/out/delivery/`.

| case | precond | status (stop) | Φ/Φ₀ | time | memory |
|---|---|---|---|---|---|
| `column-hse-ltau` μ 1, 0.5 φ45, 0.3, 0.2 | – | converged | – | 53–54 s | 2.9 GB |
| `mhs-poisson-ltau` μ 1 | fourier / switch | max_iter (max_steps) | 2.585e-2 / 2.579e-2 | 21.4 / 11.4 min | 6.0 / 7.8 GB |
| μ 0.5, φ 45° | fourier / switch | max_iter | 2.217e-3 / 2.152e-3 | 20.2 / 8.0 min | 6.4 / 7.9 GB |
| μ 0.3 | fourier / switch | max_iter | 6.34e-5 / 4.33e-5 | 19.8 / 8.9 min | 6.3 / 7.7 GB |
| μ 0.2 | fourier / switch | max_iter | 2.85e-4 / 2.14e-4 | 26.1 / 6.5 min | 6.2 / 7.5 GB |
| embedding μ 0.3: cold / 2 % ln T change warm / same cold | fourier | max_iter ×3 | – | 26 / 38 / 24 min | 6.3 GB |
| the same | switch | max_iter ×3 | – | 10.3 / 13.8 / 10.1 min | 7.7 GB |

| requirement | status |
|---|---|
| valid atmospheres at every μ and azimuth tested, CLI and embedding | **met** (no abnormal CG exit, no EOS-limited step) |
| column HSE at an angle | **met** (own tests at μ 1, 0.8, 0.5, 0.3, 0.2; ~1 min on one node) |
| qualified convergence (gn_tol) of `mhs-poisson-ltau` on the Bifrost cube | **not met**: every μ ends `max_iter` at 25 steps |
| a few minutes on 8 nodes / 256 CPUs | **unmeasured** (8 nodes not available); 6.5–11.4 min with `switch` on one node; four nodes measured 1.4× (Fourier) – 1.9× (block) faster than one node at fixed work |
| solve time independent of μ | only as fixed-budget times (switch 6.5–11.4 min, a 1.75× spread); the time to qualified convergence is unknown |
| warm start saves time | **not shown** (slower than cold on this cube) |

On the consistent known-equilibrium controls (`design/tau/SOLVER_TIME_DESIGN.md` §6.12) the same solver qualifies in 4
(μ 1) and 8 (μ 0.3) steps within seconds; the Bifrost snapshot is not a discrete equilibrium of the solver's model.

**Fixed-work scaling** (μ 0.3, 3 steps × exactly 100 CG iterations, seconds in the steps; hyades8/12/15 EPYC 7543 and
hyades4 EPYC 7742): Fourier 1 node × 1 rank × 32 threads 164 s, 1 × 3 × 32 128 s, 2 × 1 × 32 164 s, 2 × 2 × 16 104 s,
4 × 1 × 32 116 s; column blocks 164 / 123 / 87 s on 1 / 2 / 4 nodes × 1 × 32. Two ranks of 16 threads beat one of 32 per
node.

### Poisson modes after the threading (25 Nov 2026)

252² columns, the adjoint benchmark's settings (25 Gauss–Newton steps + `polish = 3`), Zen 3 nodes, one rank per NUMA domain
(8 ranks × 8 threads per node); multi-node over InfiniBand. Report: `HSEMHS/reports/poisson_parallel.md`.

| Mode | 1 rank × 64 threads (before): solve / adjoint | 1 node: solve / adjoint | 2 / 4 / 8 nodes: solve + adjoint |
|---|---|---|---|
| `mhs-poisson-ltau` | 631 s / 555 s | 63.5–67 s / 51–52 s | 67 / 48 / 42 s (1.7 / 2.4 / 2.7×) |
| `mhs-poisson-logm` | – | 168 s / 62 s | – |
| `mhs-poisson-z` | 281 s / 9.5 s | 12.8 s / 2.2 s | – |

The work is the same on every layout. Most of the τ and mass-axis time is the polish. The polish and the adjoint scale across nodes;
the Gauss–Newton steps do not (2.6 s on 1 node, 4.0 s on 8: their CG is dominated by the preconditioner's `Alltoallv` and the
scalar reductions, collective cost or imbalance not yet separated).

### Column-mass modes on the Bifrost cube (2–3 Nov 2026)

`IO/input-mhs-logm.nc`, 76 levels, μ = 1, one rank × 64 threads per run (`column-hse-logm`: 2 Nov, one node), against the snapshot
on the mass axis and z(τ = 1) of `out/ltaucut/truth.h5` (truth: std 30.6 km, Wilson depression −77.9 km). The Δ columns cover
log₁₀ m in [0.5, 2.6], which every cut solves, with heights after removing the mean difference at log₁₀ m = 1.5. Reports:
[`logm_2026-11-02`](HSEMHS/reports/logm_2026-11-02/README.md), [`logm_cut_2026-11-03`](HSEMHS/reports/logm_cut_2026-11-03/README.md).

| Run | Steps | Status | Time | z(τ=1) rms | Corr. | Wilson depression | rms Δ ln P | rms Δz |
|---|---|---|---|---|---|---|---|---|
| `column-hse-logm` | – | – | 14 s | 56.5 km | 0.575 | −61.7 km | 0.091 | 54.7 km |
| `logm_cut` −3.0 | 25 | `max_iter` | 1356 s | 33.7 km | 0.535 | −119.8 km | 0.070 | 35.9 km |
| −2.0 | 11 | converged | 597 s | 19.6 km | 0.769 | −81.6 km | 0.070 | 22.8 km |
| −1.5 | 7 | converged | 290 s | 19.2 km | 0.781 | −81.1 km | 0.069 | 22.4 km |
| −1.0 | 6 | converged | 231 s | 19.2 km | 0.781 | −81.8 km | 0.069 | 22.4 km |
| **−0.5** (default) | 5 | converged | 167 s | 19.3 km | 0.778 | −82.5 km | 0.069 | 22.6 km |
| 0.0 | 5 | converged | 169 s | 19.5 km | 0.776 | −82.8 km | 0.070 | 22.8 km |
| +0.5 | 5 | converged | 147 s | 19.5 km | 0.776 | −82.9 km | 0.074 | 23.2 km |

Converged is the qualified stop; time is `solve_seconds` for the cuts, wall for the column run. From −2 to +0.5 z(τ = 1) barely
moves, so this data does not pick a best cut in that range: −0.5 is kept as the equivalent of log τ = −4 and for its cost. At −3,
89 % of the cube has β < 1, and the run neither converges nor improves. These rows do not compare with the τ-mode tables:
the input's m is from the true ρ and P, and the grids, settings and code versions differ. Errors within the chromosphere
were not compared across cuts.

## Known limitations

* `mhs-poisson-z` converges slowly (Gauss–Newton on a large residual that a fixed field cannot remove); low-β layers
  inflate the pressure, hence `z_cut`.
* `mhs-poisson-ltau` on the full Bifrost cube does not qualify its stop within 25 steps at any μ (table above). The
  late steps are limited by the whole-step ln P cap (`du_cap` 2, set by the worst cell; not the 300 km height cap). At
  two saved late μ 0.3 states, radial steps of 2× the capped length and the full Gauss–Newton step raised Φ (by 5 % to
  ×132) while the capped step lowered it, so simply relaxing the cap along that direction did not help there. This does
  not show that the capped step is optimal or that another step direction (e.g. a trust-region step) could not do better;
  that was not tried for this release. A few strong-field column heights are weakly determined. The final `gn_decrement`
  of a budget-limited run is an estimate (`gn_decrement_source`).
* Iterative results depend on the BLAS thread count and the CPU at the rounding level, which a not-converged run can
  amplify. On the 24 × 18 test crop, stopped by the weak Φ rule after 24 steps, 4 vs 16 threads on one machine differ by
  58 m max (4.2 m rms) in z, 35 m (6.6 m) in z(τ=1) and 0.24 % in P; hyades20 vs hyades18 by 90 m (6.3 m), 66 m (10 m)
  and 0.39 % (relative figures of 0.86–1.97 quoted elsewhere are near z = 0). These are not differences of a qualified,
  converged atmosphere. The embedding test is therefore an
  **interface-parity** test against the standalone driver run on the same machine and threads, not a portable golden
  reference; solver correctness is covered by the Jacobian, direct-system and known-equilibrium tests.
* The multilevel (two-level, branch-aware) preconditioner of `scripts/viewing/ml_lab.jl` is experimental and not on the
  supported path (its per-step setup costs more than a loose solve; serial coarse solve).
* Column-mass modes: tested on the full cube only at μ = 1, on one rank, on one snapshot, with m from the snapshot's true ρ and P;
  μ < 1 and multiple ranks only on the test fixture, and no full-cube slanted-ray input exists yet. A cgs axis without
  `units = "g cm-2"` scales every pressure by 10 and cannot be detected. τ₅₀₀ on the mass axis is one trapezoid per level
  (no substeps), so it is less accurate across coarse hot-over-cool levels.
* Poisson modes across nodes: the polish and the adjoint scale (2.7× on 8 nodes), the Gauss–Newton steps do not scale past
  2 nodes (MPI-bound CG, see above).
* `full-mhs-z`: no production run has met its stopping rule; a run on the full cube takes more than a day on 4 nodes.
* Adjoint: the EOS derivatives are those of the table interpolant; at its slope breaks (table node pairs 1e-9 apart) the
  derivative is one-sided. The Poisson adjoints are exact only at a stationary state (use `polish` in the embedding
  options; otherwise `adjoint_embedded!` refuses). The alignment reference and the Poisson weights' layer scales are
  medians over the columns, differentiated through the middle column: fix them for anything differentiated across
  trials (`set_alignment_reference!`, `set_layer_scales!`). The Heun substep counts of the τ and mass axes change between
  neighbouring states, so the column heights and pressures jump by about one truncation error there: a finite
  difference across such a switch is wrong in that column (about 1% of the ln P derivative norm on a 64² test map, from
  one to 85 columns depending on the step); the tangent and adjoint are the one-sided derivatives.

**Code follow-ups:** propagate the full driver's status into `scripts/run.jl`; in `solve_tau` decide whether the damping
should also be lowered after a full *scaled* step (`α == sc`, currently only `α == 1`); convert units of T and B in the
τ reader. (Done on `solver-time`: the Poisson and τ column drivers return their status and do not write invalid
results.) (Axis checks — strictly increasing log τ, uniform x, y — and tests of the slab layer and the four
fixed-B modes now exist through the embedded API.)

## Documentation

| Mode | Physics (B.Sc.-level derivations) | Implementation |
|---|---|---|
| `column-hse-z` | [PDF](docs/physics/column-hse-z.pdf) · [TeX](docs/physics/column-hse-z.tex) | [PDF](docs/technical/column-hse-z.pdf) · [TeX](docs/technical/column-hse-z.tex) |
| `column-hse-ltau` | [PDF](docs/physics/column-hse-ltau.pdf) · [TeX](docs/physics/column-hse-ltau.tex) | [PDF](docs/technical/column-hse-ltau.pdf) · [TeX](docs/technical/column-hse-ltau.tex) |
| `mhs-poisson-z` | [PDF](docs/physics/mhs-poisson-z.pdf) · [TeX](docs/physics/mhs-poisson-z.tex) | [PDF](docs/technical/mhs-poisson-z.pdf) · [TeX](docs/technical/mhs-poisson-z.tex) |
| `mhs-poisson-ltau` | [PDF](docs/physics/mhs-poisson-ltau.pdf) · [TeX](docs/physics/mhs-poisson-ltau.tex) | [PDF](docs/technical/mhs-poisson-ltau.pdf) · [TeX](docs/technical/mhs-poisson-ltau.tex) |
| `column-hse-logm` | [PDF](docs/physics/column-hse-logm.pdf) · [TeX](docs/physics/column-hse-logm.tex) | [PDF](docs/technical/column-hse-logm.pdf) · [TeX](docs/technical/column-hse-logm.tex) |
| `mhs-poisson-logm` | [PDF](docs/physics/mhs-poisson-logm.pdf) · [TeX](docs/physics/mhs-poisson-logm.tex) | [PDF](docs/technical/mhs-poisson-logm.pdf) · [TeX](docs/technical/mhs-poisson-logm.tex) |
| `full-mhs-z` | [PDF](docs/physics/full-mhs-z.pdf) · [TeX](docs/physics/full-mhs-z.tex) | [PDF](docs/technical/full-mhs-z.pdf) · [TeX](docs/technical/full-mhs-z.tex) |

Shared sections are in `docs/physics/common/` (the equation of state; the adjoint) and `docs/technical/common/` (the MPI layer,
threads, NUMA layout and multi-node runs; the adjoint API). The two column-mass documents describe what differs from the τ-axis
ones. Rebuild with `bash docs/build.sh` (pdflatex, twice per document; removes `.aux/.log/.out`); updated 25 Nov 2026.

## Repository map

* `HSEMHS/src/` – the package (modes, EOS, operators, parallel layer, solvers); `HSEMHS/scripts/run.jl` – entry point.
* `HSEMHS/config/` – mode configs (`modes/`), gate0 and EOS-table configs.
* `HSEMHS/test/`, `HSEMHS/oracles/` – test suite and Python oracles; `HSEMHS/test/scripts/` – parallel test and benchmark
  launchers (`adjoint_parallel.sh`, `adjoint_benchmark.jl`, `poisson_scaling*.{jl,sh}`, `numa_bind.sh`).
* `HSEMHS/scripts/m5_bifrost/` – the full-MHS driver (`m5h_fullres.jl`, `bif_setup.jl`) and M5-era experiment and
  analysis scripts; `HSEMHS/scripts/poisson/` – the original Poisson scripts (history; the modes supersede them).
* `HSEMHS/reports/` – gate reports and earlier write-ups (`mu_mismatch_2026-11-02/`: a vertical-τ cube run at μ = 0.5
  vs μ = 1; `viewing_z_2026-11-02/`: the viewing angle in the height modes). Run outputs are not in git: each report's
  `data/` links to them on the cluster, in `HSEMHS/out/<report>/`. `docs/` – the current mode documents.
* `design/` – `DESIGN_HISTORY.md` (condensed history and decisions in force), `old/` (the original specification,
  design reviews and Codex briefs/reviews, unchanged), and one folder per new design topic (`tau/`: viewing angle).
  The code and `docs/` are current.
* `wittman-eos/` – Wittmann EOS source as distributed, and partition functions; the shim, build script and the EOS code are
  WittBifrostEOS's.
* Not in git: `IO/`, `HSEMHS/cache/`, `HSEMHS/out/`, built `libwitt`.

## Licence and attribution

HSEMHS is released under the [MIT License](LICENSE). The licence covers the code written for this project; the
Wittmann EOS code in `wittman-eos/` is third-party, keeps its own terms (not recorded in the repository), and is not
relicensed by it. The Poisson approach follows the FIRTEZ-dz inversion code
(Borrero et al.); Bifrost data: simulation en024048_hion.

## Recorded column-HSE tangent

The embedded API exports `tangent_embedded!(workspace, lnT_direction; Bx, By, Bz)` for
recorded `column_hse_ltau` and `column_hse_logm` solves. It differentiates the recorded
Heun integration, thermodynamic closure, pressure alignment and height gauge. Magnetic
keyword arguments are field directions; omitted directions are zero. Branch and substep
choices follow the recorded primal solve. Native-z column HSE and Poisson MHS tangents
are not supported by this API.

Forward/reverse product checks cover all returned thermodynamic/geometry fields,
with and without pressure alignment, in serial and across MPI column slabs.

# Configuration

A run is described by one TOML file, passed to `scripts/run.jl`. Every key has a default except those marked
**required**; a key that is not given takes its default. Unknown sections or keys are rejected with an error, which
catches typos. Ready-made configs for every mode are in `HSEMHS/config/modes/`.

Relative paths (`input.file`, `run.output`, `eos.table_file`, …) resolve from the **working directory** of the run
(`HSEMHS/`), not from the location of the TOML file.

A minimal config:

```toml
[run]
mode = "column-hse-ltau"
output = "out/my_map_colhse.h5"

[input]
file = "../IO/my_map.nc"

[physics]
g = 274.0
```

The *Modes* column below says which modes read a key: **τ** = `column-hse-ltau`, `mhs-poisson-ltau`;
**m** = `column-hse-logm`, `mhs-poisson-logm`; **z** = `column-hse-z`, `mhs-poisson-z`; **full** = `full-mhs-z`;
**all** = every mode.

## `[run]`

| Name | Default | Modes | Description |
|---|---|---|---|
| `mode` | **required** | all | One of `column-hse-ltau`, `mhs-poisson-ltau`, `column-hse-logm`, `mhs-poisson-logm`, `column-hse-z`, `mhs-poisson-z`, `full-mhs-z`; and the utility modes `eos_table`, `gate0`, `screening` (and the legacy aliases `column_hse` = `column-hse-z`, `mhs`). |
| `output` | **required** | all | Output HDF5 file. For `full-mhs-z`, a directory. |
| `overwrite` | `false` | all but full | Replace an existing output. An invalid run never replaces a file (see [Exit codes](running.md#exit-codes)). |
| `debug` | `false` | `column-hse-z` | Check that every MPI call is made from the main thread. |

## `[input]`

| Name | Default | Modes | Description |
|---|---|---|---|
| `file` | **required** | all | Input HDF5/netCDF4 file ([Input files](input.md)). |
| `temperature` | `"temperature"` | z | Name of the temperature dataset. Fixed to `temperature` on τ and mass grids. |
| `bx`, `by`, `bz` | `"B_x"`, `"B_y"`, `"B_z"` | z | Names of the field datasets. Fixed on τ and mass grids. |
| `x`, `y` | `"x"`, `"y"` | all | Names of the horizontal coordinate datasets. |
| `z` | `"z"` | z | Name of the height dataset. |
| `crop_z_m` | `[]` | z | `[zmin, zmax]` in m: keep only these levels. Empty: all. |
| `resample` | `"none"` | z | Recorded in the output; no resampling is done. |
| `sigma_x`, `sigma_y`, `sigma_z` | `""` | — | Not used. |
| `resample_dz_m` | `0.0` | — | Not used. |

## `[physics]`

| Name | Default | Modes | Description |
|---|---|---|---|
| `g` | `"from_input"` | all | Surface gravity [m s⁻²], or `"from_input"` to read the input attribute `gravity_m_s2`. Use `274.0` for the Sun. |

## `[eos]`

| Name | Default | Modes | Description |
|---|---|---|---|
| `table_file` | `"cache/eos_table_fullz.h5"` | all | The EOS and opacity table ([Installation](installation.md#the-equation-of-state-table)). |
| `model` | `"lte"` | all | `lte` (Wittmann). `nlte` (experimental): the hydrogen ionisation of non-equilibrium Bifrost runs, from `nlte_table_file`. |
| `nlte_table_file` | `"cache/eos_table_nlte.h5"` | all | Table used when `model = "nlte"`. |
| `lib` | `"deps/witt/libwitt"` | — | Not used; the EOS library is built and loaded by WittBifrostEOS. |
| `pf_file` | `"../wittman-eos/pf_Kurucz.input"` | all | Partition functions; checked against the table. |
| `nlte_correction` | built-in | `eos_table` | The NLTE correction used to build an NLTE table. |
| `build_if_missing` | `false` | — | Not used; build the table with `mode = "eos_table"`. |
| `prec`, `maxit` | `1e-10`, `5000` | `eos_table` | Accuracy and iteration limit of the EOS solution at each table node. |
| `abundances` | `"wittmann_default"` | `eos_table` | Element abundances. |
| `dlog10T`, `dlog10P` | `0.002`, `0.02` | `eos_table` | Table spacing in log₁₀ T and log₁₀ P. |
| `logP_range` | `[]` | `eos_table` | `[lo, hi]` of log₁₀(P/Pa) covered; empty: from the `gate0` envelope. |
| `envelope_from` | `"reports/gate0_bifrost385.h5"` | `eos_table` | The `gate0` output giving the T (and P) range. |
| `validate_points` | `1000000` | `eos_table` | Random points at which the table is checked against the direct EOS. |
| `refine_max_levels` | `5` | `eos_table` | Largest number of local refinement levels of the table grid. |

## `[tau_grid]`

| Name | Default | Modes | Description |
|---|---|---|---|
| `align` | `"ptot"` | τ, m | How the columns are placed relative to each other: `ptot` makes P + B²/2μ₀ equal at one height (magnetic tension neglected); `none` puts z = 0 at log τ = 0 (log₁₀ m = 0) in every column. A global gauge then sets the mean z(τ₅₀₀ = 1) to zero. |

## `[poisson]`

Settings of the force-balance solvers. Those marked τ apply to `mhs-poisson-ltau` and `mhs-poisson-logm`; those marked z
to `mhs-poisson-z`.

| Name | Default | Modes | Description |
|---|---|---|---|
| `logtau_cut` | `-4.0` | τ | Levels with log₁₀ τ₅₀₀ ≥ this are solved; above it the layers stay hydrostatic. |
| `logm_cut` | `-0.5` | m | The same on the mass axis, log₁₀(m / kg m⁻²). |
| `cut_frame` | `"vertical"` | τ, m | `vertical`: the cut is at vertical depth (on the line of sight at `logtau_cut` − log₁₀ μ); `los`: on the line-of-sight axis. |
| `z_cut_m` | `1.0e6` | z | Heights z ≤ this [m] are solved; column HSE above. |
| `max_steps` | `0` | τ, m, z | Outer Gauss–Newton steps; 0 means the mode default (25 on τ and mass grids, 100 on the height grid). |
| `stop` | `"gn"` | τ, m | `gn`: stop when the predicted relative decrease of a step is below `gn_tol` on `gn_consec` steps, confirmed at the returned state; `phi`: the rule of `rtol`, `n_consec`. |
| `gn_tol` | `1.0e-3` | τ, m | Tolerance of the `gn` rule. |
| `gn_consec` | `2` | τ, m | Consecutive steps for the `gn` rule. |
| `rtol` | `1.0e-4` | τ, m, z | `phi` rule: relative decrease ΔΦ/Φ below this … |
| `n_consec` | `3` | τ, m, z | … on this many consecutive steps. |
| `cg_tol` | `1.0e-3` | τ, m, z | Relative tolerance of each conjugate-gradient solve (`forcing = "fixed"`). |
| `cg_maxit` | `80` | τ, m, z | Iteration limit of each conjugate-gradient solve (`forcing = "fixed"`). |
| `forcing` | `"fixed"` | τ, m | Accuracy of the linear solves: `fixed` (`cg_tol`, `cg_maxit`) or `ew` (Eisenstat–Walker tolerance in [`eta_min`, `eta_max`], at most `cg_cap` iterations). |
| `eta_min`, `eta_max` | `0.005`, `0.1` | τ, m | Range of the `ew` tolerance. |
| `cg_cap` | `200` | τ, m | Iteration limit with `forcing = "ew"`. |
| `precond` | `"fourier"` | τ, m | Preconditioner: `fourier` (one per horizontal Fourier mode, from layer medians), `block` (exact column blocks), `hybrid` (blocks plus low-wavenumber Fourier, `klow`), `switch` (`fourier`, then `block` once a solve reaches its iteration limit; faster on strong fields, about 1.5 GB more per rank). |
| `klow` | `8` | τ, m | Wavenumbers treated by Fourier in `hybrid`. |
| `lm` | `"alpha"` | τ, m | Update of the Levenberg–Marquardt damping: `alpha` (from the step scale), `gain` (gain ratio), `fixed`. |
| `lm_mu0` | `0.0` | τ, m | Initial damping. |
| `damping` | `"reg"` | τ, m | `reg` (horizontal regularisation) or `marquardt` (needs `block` or `hybrid`). |
| `dc_cap_m` | `3.0e5` | τ, m | Largest change of a column's height in one step [m]; the whole step is scaled down to respect it. |
| `qual_maxit` | `400` | τ, m | Conjugate-gradient budget of the check that confirms the stop. |
| `anchor_w` | `1.0` | z | Weight of the term fixing the mean ln P on the bottom plane. |
| `horiz_weight` | `1.0` | τ, m | Factor on the weights of the horizontal residuals (sensitivity tests). |
| `lnp_bound` | `0.0` | τ, m | Diagnostic: > 0 keeps every solved ln P within ± this of the start. |
| `cut_dlnp` | `0.0` | τ, m | Diagnostic: added to the starting ln P on the cut level and below. |
| `height_reference` | `"auto"` | τ, m | Level whose height is the unknown of each column: `cut`, or `tau1`, the level nearest log₁₀ τ = 0 (log₁₀ m = 1.5 on the mass axis; the cut when that level is above it). `auto` (default) is `tau1` for a run without a cut (the cut at the second level, only the top level fixed, e.g. `logtau_cut = -7.95` with `cut_frame = "los"` on an axis from −8 in steps of 0.05) and `cut` otherwise, as before; the log names the anchor used. A recorded solve (adjoint, tangent) and `polish` > 0 always use `cut`. `auto` and `cut` leave the config hash as it was. With `tau1` a start file keeps its heights at the τ = 1 level: a solution with a cut at −4 restarted without a cut starts at its own z(τ = 1) (with the top anchor it moved by about −500 km). The same objective and minimum by another solver path (heights may differ by a column shift in the Nyquist mode, which the centred differences of Φ do not see); not with the adjoint or tangent. |
| `balance_model` | `"legacy"` | τ, m | Force balance of the residual. `legacy`: horizontal residuals on the levels, vertical on the faces, separate weights. `full`: the 3-vector balance −∇ln P − ρg ẑ/P + L/P on the faces in Cartesian components, with one isotropic metric (the vertical residual per unit height; the horizontal ones averaged onto the faces from the levels, where they are taken along the τ surfaces, and made Cartesian with the vertical residual times the slope of the τ surfaces; all scaled by the start face thickness); forward only, vertical columns or plane-parallel views, `polish = 0`, `horiz_weight = 1`. Every `precond` works (the column blocks are those of the face rows); `fourier` is recommended for the steps: the column blocks solve each step's linear system with fewer CG iterations on the τ axis but did not save steps or time on a Bifrost τ cube, and without a cut stall unless damped (`damping = "marquardt"`, still far slower than `fourier` there). The stop check uses the column blocks, as for `legacy`. `suppressed` and `anisotropic` weight the gas-pressure part G = −∇ln P − ρg ẑ/P and the Lorentz part M = L/P of that vector differently on each face, with the field direction b and plasma β = 2μ₀P/B² of the face taken from the start (means of its two levels) and kept fixed (β follows the pressure with `beta_update = "consistent"`): `suppressed` is G + f M with f = (β/β*)² below β* = `suppress_beta_star`, 1 above (Borrero et al. 2021, A&A 647, A190); `anisotropic` keeps the component along b in full and weights the perpendicular components by w = β^p/√(β^2p + β*^2p) (`aniso_p`, `aniso_beta_star`), and with `aniso_eps` = ε > 0 adds the perpendicular part of G alone, weighted by ε√(1 − w²). The same limits as `full`. |
| `suppress_beta_star` | `0.5` | τ, m | β* of the `suppressed` balance. |
| `aniso_beta_star`, `aniso_p`, `aniso_eps` | `0.135`, `0.62`, `0.0` | τ, m | β*, p and ε of the `anisotropic` balance. |
| `beta_update` | `"frozen"` | τ, m | Plasma β of the faces in the `anisotropic` weights. `frozen`: from the start (2μ₀ P̄/(B²)‾ with the arithmetic mean of P of the two levels) and kept fixed. `consistent` (hybrid only: `balance_model = "anisotropic"` with `aniso_eps` > 0; otherwise refused): from the current pressure at every evaluation, 2μ₀ √(P_k P_k+1)/(B²)‾ (the geometric mean; at the start it differs from the frozen value by ln cosh(Δln P/2) in ln β), with its derivative in the Jacobian; the field direction and the face scales stay those of the start. Each step logs the 1/50/99 % quantiles of ln β/β_start and of w, the end Φ with β frozen at the result and at the start. Reusing the weights of a solve (`weights`) needs the same `beta_update`. |
| `reliability` | `"none"` | τ | Fixed atmospheric reliability of the hybrid balance (`balance_model = "anisotropic"` with `aniso_eps` > 0; refused otherwise and on the mass axis): every row of face f (b·r̃, w P⊥r̃, ε√(1 − w²) P⊥G̃) is multiplied by R_f, Φ = Σ wf s_f² R_f² [(b·r)² + w²\|P⊥r\|² + ε²(1 − w²)\|P⊥G\|²]. `logistic`: R_f = R_min + (1 − R_min)/(1 + 10^(−p (log₁₀ τ_f − log₁₀ τ_c))), log₁₀ τ_f the mean of the input axis values of the face's two levels (τ along the line of sight), computed once: constant data, no derivative terms. Every pressure level stays an unknown; above τ_c its rows weigh R_min². The regularisation of the step on each ln P level is divided by its R² (the larger R² of its two faces; the height unknown unchanged): with the reliability on, the ln P of unreliable levels, which reliable rows of neighbouring columns reach through the common heights, would otherwise take large, weakly determined steps that keep the solve from converging; ereg is not part of Φ (the minimiser is the same), it holds such levels near their current values. The start logs R² at a few faces. The RMS of the log is √(Φ/W) with W = 3 Σ wf R²; the band summaries (`bands`) are the unweighted residuals, without R. Reusing weights and resuming a checkpoint need the same settings (the weights keep wf without R and carry R as `rel` and the parameters as `rel_par`). Not set: the config hash is unchanged. |
| `reliability_logtau_c`, `reliability_p`, `reliability_min` | `-5.5`, `3.0`, `1e-6` | τ | log₁₀ τ_c (finite), p (> 0) and R_min (0 < R_min ≤ 1; 1 gives R ≡ 1, the same solve as `none`) of the `logistic` reliability. |
| `vertical_quadrature` | `"auto"` | τ | Heights dz = −μτ/χ d ln τ and the vertical rows of each interval. `trapezoid`: the trapezoid of the two levels (as before). `simpson4`: composite Simpson on 4 substeps (3 interior points from the EOS table) with ln T and ln P linear in ln τ inside the interval; the vertical row Δln P − ∫ (gρ − L_z) a/P d ln τ on the same substeps and weights, with L_z/P linear in ln τ between the levels; heights stay strictly monotonic; exact Jacobian. `auto` (default): `simpson4` without a cut (the cut at the second level) on the τ axis with vertical columns, `trapezoid` otherwise (cut runs unchanged, bit-identical; the config hash is unchanged unless set). Refused on the mass axis, in the inclined geometry and with `polish`; forward only (a recorded solve takes `trapezoid`). In the transition region the trapezoid misplaces z(τ = 1)-anchored heights by hundreds of km at the top; 4 Simpson substeps follow 64 to 0.25 % (p99) on the Bifrost τ cube. |
| `horizontal_derivative` | `"auto"` | τ | Horizontal derivatives of the balance. `tau_surface`: along the τ surfaces with the chain rule (as before). `common_height`: Cartesian ∂x, ∂y at the node's own height: each neighbouring column (x ± 1, y ± 1, periodic) is interpolated at that height in its own height profile (cubic Hermite in z with central-difference slopes, C¹; ln P and the field components), then centred differences; this gives −∂x ln P + L_x/P directly (no −W ∂x z term, no −z̄ r_z correction in the face models) and the horizontal derivatives of B in J = ∇ × B (∂z stays along the column). A height above a neighbour's top or below its bottom takes the neighbour's end value with zero height derivative; the log counts these ("neighbour heights outside"). Exact Jacobian in both columns' heights and ln P; column blocks exact; Fourier rows with the layer-median slope of ln P. `auto` (default): `common_height` without a cut on the τ axis with vertical columns, `tau_surface` otherwise; the same limits as `vertical_quadrature`. Linear interpolation in z makes Φ only continuous in the heights; on a Bifrost τ cube the Gauss–Newton steps then stalled where node heights sat on neighbour levels, hence the Hermite rule. |
| `step_control` | `"auto"` | τ | What a step over the caps (`du_cap` 2 in ln P, `dc_cap_m` in height) does. `cap`: the whole step is scaled down (as before). `trust`: a step the caps would scale below one half is solved again with the damping raised (×4, from 1), as `damping = "marquardt"` does, with the damping shape of `damping = "reg"` (with the reliability, 1/R² of each level: unreliable levels are damped first). `auto` (default): `trust` without a cut on the τ axis, `cap` otherwise. Solver path only (not the objective; not checked on resume). |
| `start_file` | `""` | τ, m | Start the solve from an earlier output of these modes for the same cube (same axis to 10⁻⁹, x, y and view; the path as given, like `input.file`), e.g. to rerun with another `logtau_cut` from a converged solution: ln P on every level from the file, so the fixed pressure at the (new) cut is the file's, and the heights at and above the cut from its `z_m` (those below follow from ln P). T and B come from the input as usual; the weights of Φ are formed at this start. Not with the adjoint or tangent (forward only). |
| `checkpoint_every` | `0` | τ, m | After every this many accepted steps write the checkpoint `<output stem>.ckpt.h5` (0: off). See [Checkpoint, stop and resume](#checkpoint-stop-and-resume). |
| `resume` | `false` | τ, m | `start_file` is a checkpoint: continue its solve (same objective, step count and damping) instead of starting a new one from its state. |

The faster settings used for the benchmarks are `lm = "gain"`, `forcing = "ew"`, `precond = "switch"`.

**No-cut runs, provisional engineering settings.** For a run without a cut (`logtau_cut = -7.95`, `cut_frame = "los"`
on an axis from −8 in steps of 0.05) the operators and step control resolve by `auto` to `simpson4`, `common_height`
and `trust`, and the height anchor to `tau1`. The validation runs (HSEMHS PR #36) used `balance_model = "anisotropic"`,
`aniso_p = 0.62`, `aniso_beta_star = 0.135`, `aniso_eps = 1.0`, `beta_update = "consistent"`, `reliability = "logistic"`
with `reliability_logtau_c = -4`, `reliability_p = 3`, `reliability_min = 1e-6`, `precond = "fourier"`, a
`start_file` from a solution with the cut at −4 and `checkpoint_every` for the long runs (config/modes/mhs-poisson-ltau-nocut.toml).
These are provisional engineering settings, not calibrated choices: the reliability midpoint keeps the photosphere
realistic, and above about log τ −5 the ln P stay held by the regularisation.

### Checkpoint, stop and resume

`mhs-poisson-ltau` and `mhs-poisson-logm` write nothing until the solve ends. With `checkpoint_every = N` the solve
writes, after every N-th accepted step, the checkpoint `<output stem>.ckpt.h5` (`out.h5` → `out.ckpt.h5`): the output
of the mode at that state (the same datasets and gauge as the final output, `stop_reason = "checkpoint"`, so it is a
valid `start_file`) plus a group `/checkpoint` with what a resume needs: ln P of every level (`lnP`, not rounded through
`Pgas`), the unknown heights `c` and the heights above the cut relative to it (`zrel`, not gauged), the weights of Φ
(`wc`, `wf`, `ereg`), the layer scales (`H`, `dz`) and, for the face models, the frozen face data (`sf`, `bfx`, `bfy`,
`bfz`, `beta`; β of the start with `beta_update = "consistent"`; with `reliability`, `rel` and `rel_par`). Attributes `ckpt_*` hold the step, Φ, Φ₀, the damping
μ, the counters of the stop rules, the cut and reference levels, the grid and every `[poisson]` setting
(`ckpt_opt_*`), with `config_hash` and `wall_time`. The file is written collectively to `<…>.ckpt.h5.tmp` and renamed:
only the latest checkpoint is kept, always complete. On a 561 × 561 × 251 τ cube (cut at −4, legacy) a checkpoint is
7.2 GB (the output 6.3 GB plus ln P), written in about 10 s; the face models add five face arrays (about 2 GB). A run refuses to start when its checkpoint file exists, unless it resumes from that
file or `run.overwrite = true`.

Stop: create the file `<output>.stop` (`out.h5.stop`). Rank 0 tests for it at the end of every accepted step; the solve
then stops (`stop_reason = "user_stop"`, no final stationarity solve), writes a checkpoint and the normal output,
removes the stop file and exits 0. A stop file that exists at the start stops the run after its first step.

Resume: `start_file = "out.ckpt.h5"` with `resume = true` continues the checkpointed solve. It starts from the exact
ln P and heights of the checkpoint, takes its objective data instead of forming new weights at that state, its
damping μ and stop-rule counters, and continues the step count (`max_steps` counts all steps, so raise it to go
further); `phi_start` is the original start's, and the output has `resumed_after_step`. The resumed solve minimises the
same Φ and takes the same steps as an uninterrupted run (bitwise on the same ranks and threads; the work counters cover
the resumed part only). It is refused (exit 4) when the file is not a checkpoint of this mode, lacks objective data of
the balance model, or differs from the run in axis, x, y, view, T, B, EOS table, g or a setting of the objective
(`logtau_cut`/`logm_cut`, `cut_frame`, `balance_model` and its parameters, `beta_update`, `height_reference`,
`reliability` and its parameters (a checkpoint written before these keys counts as `none`), `vertical_quadrature`,
`horizontal_derivative` (a checkpoint without them counts as `auto`), `horiz_weight`, `cut_dlnp`, `lnp_bound`, `polish`), or when Φ at the checkpointed state is not the checkpoint's. Other
`[poisson]` settings may differ (logged): they change the solver path, not Φ. Without `resume` a checkpoint is an
ordinary `start_file`: a new solve from that state with weights formed there.

## `[view]`

| Name | Default | Modes | Description |
|---|---|---|---|
| `mu` | `1.0` | all but full | cos θ of the line of sight, 0 < μ ≤ 1. |
| `azimuth_deg` | `0.0` | all but full | Azimuth φ of the line of sight, from +x toward +y, in degrees. |
| `geometry` | `"plane_parallel"` | all but full | `plane_parallel` or `inclined` ([Viewing angle](modes.md#viewing-angle)). |

## `[column_hse]`

| Name | Default | Modes | Description |
|---|---|---|---|
| `P_ref` | **required** (z) | z | Pressure [Pa] at the anchor of every column, or `"from_input"` (attribute `P_ref_Pa`). |
| `anchor` | `"bottom"` | z | Where `P_ref` is imposed: `bottom`, `top`, or `height` (at `z_ref_m`). |
| `z_ref_m` | `0.0` | z | Anchor height [m] for `anchor = "height"`. |
| `n_sub` | `4` | z | Initial RK4 substeps per interval. |
| `adapt` | `true` | z | Double the substeps until the result changes by less than `rk_tol`. |
| `rk_tol` | `1e-6` | z | Tolerance in ln P of the substep doubling. |
| `n_sub_max` | `64` | z | Largest number of substeps. |

## `[tau]`

| Name | Default | Modes | Description |
|---|---|---|---|
| `top` | `"exp_tail"` | z | τ at the top level: `exp_tail` (χ₁ H_χ, from the extinction scale height of the top two levels), `half_cell` (½ χ₁ Δz), `zero`. |
| `H_max_m` | `5.0e6` | z | Largest scale height accepted by `exp_tail` [m]; otherwise `half_cell`. |
| `mu` | `1.0` | z | Deprecated: use `view.mu`. |

## `[parallel]`

| Name | Default | Modes | Description |
|---|---|---|---|
| `px`, `py` | `0`, `0` | `column-hse-z` | Ranks along x and y (0: chosen automatically). The other modes split x only. |

## `[output]`

| Name | Default | Modes | Description |
|---|---|---|---|
| `parallel_hdf5` | `false` | all but full | Write with collective MPI-IO when there is more than one rank, HDF5 has MPI-IO, and the output is on a file system in `parallel_fs`; otherwise rank 0 creates the file and the ranks write in turn. |
| `parallel_fs` | `["lustre", "gpfs", "beegfs", "pvfs2", "orangefs", "panfs", "wekafs"]` | all but full | File-system types counted as parallel. |
| `compression` | `4` | `column-hse-z` | Deflate level of the output. |

## `[full_mhs]`

Read by `full-mhs-z` only.

| Name | Default | Description |
|---|---|---|
| `run` | `"run"` | `run`, or `smoke` (a 42 × 42 grid that runs every code path in minutes). |
| `wall_hours` | `24.0` | Wall-time limit. |
| `ckpt_hours` | `1.0` | Interval between checkpoints. |
| `init_iter` | `3000` | Iterations of the initial vector-potential fit. |
| `restart` | `""` | Checkpoint to resume from. |
| `sigma_rel` | `0.0` | Field penalty scale σ_B = `sigma_rel` · |B| ⊕ 5 G. |
| `trust_region` | `false` | Trust-region steps instead of a line search. |
| `stop` | `"phi"` | `phi`: \|ΔΦ\|/Φ < `phi_rtol` on 3 accepted steps; `dz`: change of z(τ = 1). |
| `phi_rtol` | `1.0e-6` | Tolerance of the `phi` rule. |

## Utility and legacy sections

`[gate0]` configures `mode = "gate0"`, the audit of a raw Bifrost cube that gives the T and P envelope of the EOS table:
`crop_z_m` `[-0.5e6, 3.0e6]`, `stride` `4`, `target_heights_m` `[3.0e6, 2.0e6, 1.5e6, 1.0e6, 0.5e6, 0.0, -0.5e6]`,
`P_top` `0.1`, `sigma_rel` `0.05`, `sigma_floor_T` `5.0e-4`, `ell_factor` `2.0`, and the dataset names `pressure`
(`"gas_pressure"`), `density` (`"density"`), `vx`, `vy`, `vz` (`"velocity_x"`, …).

`[screening]` configures `mode = "screening"`, a force-budget report of a `column-hse-z` output: `colhse_file` `""`,
`ell_factor` `2.0`, `write_maps` `false`.

`[mhs]` configures the legacy mode `mhs` (an earlier joint pressure-and-field solver; use `full-mhs-z`). Its keys and
defaults: `anchor_plane` `"bottom"`, `P_ref` (**required** for `mhs`), `data_kind` `"real"`, `sigma_B` `"synthetic"`,
`sigma_rel` `0.05`, `sigma_floor_T` `5.0e-4`, `lambda_D` `1.0`, `lambda_S` `1.0e-3`, `lambda_U` `1.0e-6`, `lambda_Uz` `0.0`,
`lambda_Q` `1.0`, `data_on_faces` `true`, `collapse_du` `3.0`, `xtol_rel` `1.0e-3`, `xtol_window` `100`,
`lorentz_bfirst` `1.0`, `b_first_iter` `2000`, `lambda_F` `"discrepancy"`,
`lambda_F_grid` `[1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4]`, `bisect_ratio` `1.5`, `lbfgs_m` `10`, `max_iter` `5000`,
`gtol_rel` `1.0e-6`, `ftol_rel` `1.0e-10`, `ftol_window` `20`, `ls_c1` `1.0e-4`, `ls_c2` `0.9`, `ls_max_evals` `20`,
`tol_rms` `"auto"`, `tol_p99` `"auto"`, `init` `"column_hse"`, `checkpoint_every` `200`, `restart_from` `""`.

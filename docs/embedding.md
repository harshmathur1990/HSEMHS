# Calling HSEMHS from Julia

Besides the configuration files, the fixed-field modes can be called from Julia code, for example inside an inversion
loop. The calls are collective over an MPI communicator; each rank passes its own slab of columns.

```julia
using HSEMHS, MPI
MPI.Init()

ws = prepare_embedded(MPI.COMM_WORLD, :mhs_poisson_ltau;
                      axis = logtau,                  # log10 τ500, increasing (top first)
                      x = x, y = y,                   # global, uniform, increasing [m]
                      eos = "cache/eos_table_fullz.h5",
                      g = 274.0,
                      column = ColumnTauOptions(align = "ptot"),
                      poisson = PoissonTauOptions(logtau_cut = -4.0),
                      view = ViewOptions(mu = 1.0))

res = solve_embedded!(ws, lnT, Bx, By, Bz)             # ln(T/K) and B [T] on this rank's slab, (vertical, y, x)
res.status.status, res.status.reason                  # converged, :converged
z, P, z1 = res.z, res.Pgas, res.z_tau1                 # [m], [Pa], (y, x) [m]

keep = snapshot(res)                                  # res is overwritten by the next solve
free_embedded!(ws)
```

## Modes

`:column_hse_z`, `:mhs_poisson_z`, `:column_hse_ltau`, `:mhs_poisson_ltau`, `:column_hse_logm`, `:mhs_poisson_logm`.
The column options are a `ColumnZOptions` (height modes: `anchor`, `P_ref`, …) or a `ColumnTauOptions` (τ and mass
modes; `ColumnMassOptions` is the same type); the solver options a `PoissonZOptions`, `PoissonTauOptions` or `PoissonMassOptions`, whose fields are the keys of
[`[poisson]`](configuration.md#poisson).

## The slab of a rank

Ranks own contiguous ranges of x columns, and every rank holds all y. The arrays passed to `solve_embedded!` and returned
in `res` have the shape `(vertical, ny, nx_rank)`. `slab_range(nx, nranks, rank)` gives the x columns of a rank (rank from 0), the same split
`prepare_embedded` uses.

## The result

`res` (an `EquilibriumResult`) has `lnP`, `Pgas` [Pa], `rho` [kg m⁻³], `ne` [m⁻³], `chi500` [m⁻¹], `tau500`,
`logtau500`, `z` [m], `z_tau1` (y, x) [m], `eos_flags`, `Pgas_start` (the column-HSE start of the Poisson modes) and
`status`, with the outcome, the number of steps and timing in `status.stats`.

## Options of `solve_embedded!`

| Keyword | Description |
|---|---|
| `start = :previous` | `mhs-poisson-ltau`, `-logm`: start from the last solution of this workspace, corrected for the change of the column HSE (a warm start for inversion loops). Default `:column_hse`. |
| `record = true` | Keep what the adjoint and tangent need (see [Derivatives](#derivatives)); the next solve ends the record. |
| `lnne` | Column modes on the height and τ grids: take the electron density as given; P and ρ follow from (T, nₑ) through the EOS with no hydrostatic integration. |

## A field in the observer's frame

`solve_embedded!` takes the field in the local frame. For a field as an inversion returns it,

```julia
Bx, By, Bz = los_to_local(Blos, Bperp, azimuth, mu, azimuth_deg)    # azimuth in radians; local_to_los is the inverse
```

with the conventions of [Input files](input.md#optical-depth-grid) and the workspace's view.

## Derivatives

Every embedded mode has an adjoint: the cotangents of a solve's outputs pulled back to its inputs (ln T and the
cell-centred B), at a cost that does not depend on how many inputs a caller varies; and a tangent, the forward
derivative along one direction of them.

```julia
res = solve_embedded!(ws, lnT, Bx, By, Bz; record = true)      # keeps what the adjoint needs; any later solve ends it
bar = EquilibriumCotangent(ws)                                 # zeros on this rank's slab, (vertical, y, x)
bar.rho .= …; bar.Pgas .= …; bar.z .= …                        # any of Pgas, lnP, rho, ne, chi500, tau500, logtau500, z
adj = adjoint_embedded!(ws, bar)                               # collective; the record is kept, so several cotangents work
adj.lnT, adj.Bx, adj.By, adj.Bz                                # ∂ℓ/∂ln T and ∂ℓ/∂B on the slab
adj.status                                                     # :exact or :stationary; details in adj.info
tan = tangent_embedded!(ws, dlnT; Bx = dBx, By = dBy, Bz = dBz)  # collective; a rank may leave its B direction out
adjoint_embedded!(ws, bar; out = adj); tangent_embedded!(ws, dlnT; out = tan)   # into the arrays of an earlier call
```

* **Column modes** (`:exact`): the derivative of the computation the solve made, with its discrete choices (substep
  counts, table cells, τ top-closure branch, alignment level, interpolation brackets) fixed. It agrees with finite
  differences of the solver to 3e-10…3e-8; the tangent agrees with the adjoint to 1e-12.
* **Poisson modes**: the implicit-function derivative of the stationary point of the solve's objective Φ, with the exact
  Hessian; the products with it, the mixed term and the solution's heights are central differences of analytic
  gradients. The tangent agrees with the adjoint to 1e-6. `adj.status` is `:stationary` when one undamped Newton step from the returned state predicts a relative
  decrease of Φ ≤ `stationary_tol` (1e-6). The Gauss–Newton solves can stop short of that point; `polish = n` in
  `PoissonZOptions` or `PoissonTauOptions` (default 0; not a `[poisson]` key) adds up to n Newton steps after the solve, so
  that the returned state is the one the adjoint differentiates.
* **A Poisson solve short of its stationary point is refused**, by the adjoint and the tangent alike: `adj.status` is then
  `:not_stationary`, and `on_not_stationary` decides what happens: `:error` (default, the call throws), `:warn` or
  `:ignore`. So is one whose Newton step, or whose derivative's own linear solve, does not end normally (an indefinite
  Hessian). The state is assessed once per recorded solve. The τ
  and mass-axis options that change Φ (`horiz_weight ≠ 1`, `lnp_bound`, `cut_dlnp`) are refused outright.
* **Fix the references when you differentiate across solves.** With `align = "ptot"` every column is shifted so that its
  total pressure equals one reference, by default the median over the map at each solve; the Poisson weights use median
  layer scales of the start. Medians over many columns are not differentiable at the scale of a solver step (on a 252²
  map the height derivative was wrong by 93 % for 1 K steps). After a first solve, fix them:
  `set_alignment_reference!(ws, alignment_reference(ws))` (or `ColumnTauOptions(align_reference = lnP)`) and
  `set_layer_scales!(ws, layer_scales(ws))`. Their derivatives are then zero.
* Keywords of `adjoint_embedded!`: `on_not_stationary` (`:error`), `cg_tol` (1e-10), `cg_maxit` (1000), `gauss_newton`
  (false: the Gauss–Newton Hessian instead, for comparison), `stationary_tol` (1e-6). `tangent_embedded!` takes `on_not_stationary` and `stationary_tol`. A solve with a given nₑ (`lnne`) is
  forward only and has no adjoint.
* Once warmed up, a workspace reuses its buffers: the column modes allocate nothing that grows with the slab, and with
  `out` neither do their adjoints and tangents.

The derivations are in the implementation documents ([Derivations and implementation](documents.md)).

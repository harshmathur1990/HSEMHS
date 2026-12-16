# Plan: Poisson-mode derivatives for an inversion (16 Dec 2026)

**State after the `gradcheck-fixes` branch.** The column modes on the τ and mass axes have a forward tangent
(`tangent_embedded!`) and an adjoint that agree with each other and with finite differences, and their alignment
reference can be fixed (`set_alignment_reference!`) so that the derivative holds at the step sizes of an inversion. The
Poisson modes (mhs-poisson-z, -ltau, -logm) have an adjoint, which is exact at a stationary state (`polish ≥ 3`) and now
refuses otherwise; their weights' layer scales can be fixed (`set_layer_scales!`). They have no tangent, and FFNOInversion
does not accept them (`equilibrium.model = "mhs"` is rejected, "Phase 4"). Its matrix-free Levenberg–Marquardt needs both
a tangent and an adjoint of the whole forward model, so it cannot run a Poisson mode.

This plan lists what an inversion with a Poisson mode needs, in order, with what each step reuses.

## 1. Tangent of mhs-poisson-ltau and -logm

The forward analogue of `tau_stationary_vjp` (`src/PoissonTauAdjoint.jl`). Unknowns x = (c, the cut heights; u, ln P
below the cut); inputs a = (ln T, B, ln P at the cut, the heights above it relative to the cut, the weights).

1. **The start.** `column_tau_tangent!` and the alignment tangent (`src/Tangent.jl`) give u̇ and ż of the column-HSE
   start, hence u̇ at and above the cut, ż_rel and ċ_start. With the alignment reference fixed, the alignment tangent is
   per column.
2. **The weights.** With the layer scales fixed they are constants: no tangent. (With medians the tangent of each scale
   is the median column's, the derivative this branch moves away from.)
3. **Right-hand side.** b = −(∂G/∂a)·ȧ, by central differences of `resid_vjp` (as the adjoint's mixed term) with the
   inputs of the problem moved by ±εȧ, `to_slots(cbar, ubar)`.
4. **Solve.** P H P ẋ = P b with `tau_newton_ops` (`Hop!`, `Mop!`, `proj!`) and `pcg!`, the operator the adjoint uses.
   H is symmetric (the Hessian of Φ) and P an orthogonal projection, so the same operator serves; the finite-difference
   Hessian–vector product is symmetric only to O(ε²). Add back the null-mode part of ċ_start (uniform shift, Nyquist
   modes), as `cnull` does in the adjoint.
5. **Outputs.** Heights: the forward version of `heights_vjp`. State (P, ρ, nₑ, χ₅₀₀): `state_d`, as in
   `tangent_embedded!`. Gauge, and log τ on the mass axis: the code in `tangent_embedded!`. A start accepted unchanged
   (`steps == 0`, no polish): the start's tangent.
6. **Status.** As the adjoint: the tangent of a non-stationary solve is refused.

Validation: the dot-product check ⟨ȳ, J δa⟩ = ⟨Jᵀȳ, δa⟩ to ~1e-8, and finite differences per output on the 11 × 12
fixture and on a tiled map of a few thousand columns (as `out/gradfix_2026-12-16/many_columns.jl`), with polish. Cost:
about one adjoint per tangent (the CG solve dominates).

## 2. Tangent of mhs-poisson-z

As above, plus forward versions of what exists only as adjoints:

- the RK4 column tangent of the height-grid column HSE (only `hse_column_vjp!` exists);
- `continuation_vjp!` (the hydrostatic continuation above z_cut) and the τ integration on the height grid
  (`tau_column`, `inclined_tau`);
- the Lorentz-force tangent (J × B is bilinear in B);
- the anchor: the bordered system H u̇ + κ c = b, cᵀu̇ = cᵀu̇₀, with `newton_ops` and its projection.

## 3. FFNOInversion ("Phase 4", docs/hsemhs-integration/phase-4-mhs-modes.md)

1. **Configuration.** Accept `model = "mhs"`, with a `[equilibrium.poisson]` section that passes the Poisson options
   through, `polish` included. Require `polish ≥ 3` whenever derivatives are wanted (every solver here).
2. **Fixed references.** As `align_reference = "initial"` does for the alignment: at `prepare_equilibrium`, solve the
   initial atmosphere once, then fix the alignment reference and the layer scales (`set_layer_scales!`), and record both
   in the provenance.
3. **Non-convergence.** Implement `on_nonconvergence = "reject_trial"` (parsed today, never read): an invalid or
   non-stationary equilibrium gives the trial an infinite objective, which every line search rejects; `"abort"` stops.
   A valid but unconverged solve (`:max_steps`, `:no_descent`, `:unresolved`) is accepted as normal today.
4. **Derivative status.** `equilibrium_vjp!` returns HSEMHS's status, which the gradient paths only log; with the
   adjoint now refusing `:not_stationary`, catch that and reject the trial (or stop) consistently.
5. **Tangent.** `supports_equilibrium_tangent` and `equilibrium_jvp!` for the Poisson modes once 1 and 2 exist.
6. **Smaller gaps.** `equilibrium_vjp!`/`equilibrium_jvp!` do not pass log τ₅₀₀ (it varies on the mass axis);
   `population_jvp_geometry!` refuses a z tangent for a non-mesh FFNO model; warm starts must stay off (they make the
   objective depend on the trial history and the adjoint treats the previous solution as a constant); the zero-B
   dispatch of the Phase-4 design is not implemented.

## 4. Cost and scaling (252² × 96, 16–32 ranks)

From reports/poisson_parallel.md (mhs-poisson-ltau, 25 steps + polish 3): solve 35.6 s and adjoint 31.2 s on 16 ranks,
28.1 s and 20.0 s on 32. One LM iteration (1 recorded forward, 3 VJPs for the gradient and curvature probes, up to 20
JVP + VJP pairs in CG, trial forwards and restores) would spend roughly 20–25 min in the equilibrium alone at 16 ranks,
before the FFNO and synthesis. The Gauss–Newton steps do not scale past two nodes (the Fourier preconditioner's
Alltoallv and the CG reductions), the polish and the adjoint do.

## 5. Order

1, then 3.1–3.4 (usable with L-BFGS, VJP only), then 2 and 3.5 (the matrix-free LM).

# run.mode = "column-hse-ltau" and "mhs-poisson-ltau": atmospheres given on a log10 τ500 grid (inversion output), from
# HSEMHS-Scripts/HSEMHS/scripts/poisson/poisson_tau.jl (column HSE in τ) and HSEMHS-Scripts/HSEMHS/scripts/poisson/poisson_tau_direct.jl (the direct Poisson solve).
#
# Column HSE in τ: d ln P/d ln τ = g τ ρ/(χ P), dz/d ln τ = −τ/χ, integrated down from the top (P = g τ ρ/χ there) with
# adaptive Heun substeps (ln P changes ≤ 0.05 per substep), no limit on the rise of ln P (with P = g m this is
# d ln m/d ln τ = τ/(κ m), and dz = −dm/ρ: heights strictly decrease); a column whose pressure leaves the EOS table is
# returned as failed (NaN below that level), not altered; columns aligned so that P + B²/2μ₀ is equal at one height;
# gauge mean z(τ = 1) = 0.
#
# Poisson in τ: one Gauss–Newton (Levenberg–Marquardt) solve. Unknowns per column: ln P on the levels below the cut level
# k_c (log10 τ ≥ logtau_cut) and the height c of that level; heights from the pressure, z_k = c + Σ Δz,
# Δz = −∫ τ/χ(T, P) d ln τ (trapezoid): a lower-triangular operator down each column. Above k_c the column is
# τ-hydrostatic (fixed). Residuals (relative, R = F/P): vertical Δ ln P − ∫ (g ρ − L_z) τ/(χ P) d ln τ per interval,
# horizontal −∂_x ln P|_τ − (g ρ − L_z)/P ∂_x z|_τ + L_x/P per level. L = J×B from B on the τ surfaces at their heights
# (curvilinear derivatives); the Jacobian includes L's dependence on the heights. CG on the normal equations,
# preconditioned per horizontal Fourier mode by the layer-median operator A + |k|² B, diagonalised once per step.
# Arrays are (τ, y, x) slabs in x; every reduction is global (Slab.jl).
#
# Viewing angle (HSEMHS-Scripts/design/tau/VIEWING_ANGLE_DESIGN.md): the axis is τ along the line of sight, μ = cos θ. Heights use
# dz = −μ τ/χ d ln τ in both geometries, and column HSE along the ray has d ln P/d ln τ = μ g τ ρ/(χ P). The inclined
# geometry treats each column as a slanted ray x = ξ + t_x z, y = η + t_y z (t = tan θ (cos φ, sin φ)) at its footprint
# (ξ, η): ∂_z|_(x,y) = ∂_ray − t·∇_h in the Lorentz force, and the column balance is the one along the ray,
# W_n = g ρ/P − (L_z + t·L_h)/P in place of W. Plane-parallel (or μ = 1) has t = 0, i.e. the vertical-column code.
# With balance = :vertical (default; SOLVER_TIME_DESIGN.md D0) the column residual is the vertical balance
# R_v = R_ray − Δz t·R̄_h (R̄_h the mean horizontal residual of the interval's two nodes): the along-ray residual mixes the
# horizontal imbalance in with weight tan θ, which swamps the vertical balance at strong inclination.
#
# Column-mass axis (run.mode = "column-hse-logm", "mhs-poisson-logm"; `mass = true`): the axis is log10 m, m [kg m⁻²] the
# column mass above the level along the line of sight. dm = ρ dz has the form of dτ = χ dz, so every equation above holds
# with τ → m and χ → ρ: dz = −μ m/ρ d ln m and d ln P/d ln m = μ g m/P, whose solution with the top closure P = μ g m₁
# (no mass above the top level beyond m₁) is P = μ g m. The Poisson unknowns, residuals and Jacobian are the same; only
# a = μ m/ρ and its pressure derivative differ. τ₅₀₀ is then an output: dτ = (χ/ρ) m d ln m (`logtau_mass`).
#
# Balance model (`balance_model`): :legacy is Φ above, Σ wc (Rx² + Ry²) on the levels + Σ wf Rz² on the faces. :full
# collocates the 3-vector balance r = −∇ln P − ρg ẑ/P + L/P at the faces f (levels k, k+1 below the cut), one isotropic
# metric per face, in Cartesian components: r_z,f = q_f = Rz_f/Δz_f, Δz_f = z_k − z_k+1 > 0 (= −∂_z ln P − W at the face;
# the vertical residual is not averaged onto levels, so a vertical zig-zag of ln P stays penalised), and
# r_x,f = R̄x_f − z̄x_f q_f (y alike; R̄x, z̄x the means of Rx and ∂_x z|_τ of the two levels): R_x is −∂_x ln P|_τ
# − W ∂_x z|_τ + L_x/P, and with ∂_x ln P|_z = ∂_x ln P|_τ − ∂_z ln P ∂_x z|_τ the Cartesian −∂_x ln P|_z + L_x/P is
# R_x + (∂_z ln P + W) ∂_x z|_τ = R_x − r_z ∂_x z|_τ (R_x alone is that only where the vertical balance holds). Made
# dimensionless with s_f = Δz_f of the start (frozen with the weights, `face_scales!`): r̃_f = s_f r_f, so that
# r̃_z = Rz at the start, and Φ = Σ_f wf |r̃_f|² (wf the legacy face weight). Every model is r̃ = A_f G̃_f + C_f M̃_f with
# per-face maps fixed by the (fixed) field; :full is A = C = I, i.e. r̃ itself (Fx, Fy, Fz). The Jacobian is the legacy
# one averaged onto the faces, plus δ(1/Δz_f) from the δz the legacy JVP builds and the z̄ terms (δz̄ = the mean of
# ∂_xδz); the Fourier preconditioner is the layer-median A + |k|² B of these face rows (−z̄ δr̃_z as a weight 1 + |z̄|²
# on the vertical row: `setprec!`); the column blocks (`colblocks!`) are the exact diagonal blocks of J̃ᵀWJ̃,
# per-column s_f and s_f/Δz_f included (:block, :hybrid, :switch; and the stop qualification). On the 64² crop of a
# Bifrost τ cube neither beats the Fourier one in Gauss–Newton steps or time (the outer steps, not CG, limit there).
# Vertical columns only (no slant), no polish.
#
# The weighted models (`withM`) split r = G + M at the faces, G = −∇ln P − ρg ẑ/P and M = L/P, M̃_f = s_f (e^−u L)‾_f
# (mean of the two levels) and G̃ = r̃ − M̃, with data frozen at the start with s_f (`face_fields!`, returned with the
# weights): b_f = B̄/|B̄| (B̄ the face mean of B; ẑ where B̄ = 0) and β_f = 2μ₀ P̄/(B²)‾. :suppressed (Borrero et al. 2021,
# A&A 647, A190, Eq. 7) is r = G + f(β) M, f = (β/β*)² for β ≤ β* (`suppress_beta_star`), 1 above: rows r̃ − (1 − f) M̃.
# :anisotropic has the rows b·r̃ and w P⊥r̃ (P⊥ = I − bbᵀ), w = β^p/√(β^2p + β*^2p) (`aniso_p`, `aniso_beta_star`), and
# with ε = `aniso_eps` > 0 (hybrid) also ε √(1 − w²) P⊥G̃. Each is a constant linear map of (r̃, M̃) per face
# (`model_maps!`: b, α, c, e, rows p = b·v, α P⊥v, e P⊥(r̃ − M̃) with v = r̃ + c M̃), so Φ = Σ wf |rows|² has the
# Gauss–Newton metric K_f = [A C]ᵀ[A C] (`model_grad`) on (δr̃, δM̃): δr̃ as for :full, δM̃ from δ(eL) = e δL − eL δu with
# the Lorentz coefficients of `evaluate!` (`Jm!`). The column blocks include K and δM̃ exactly; the Fourier rows weight
# those of r̃ by the layer medians of K's diagonal (`model_diag`). b·L = 0 on the levels; at the faces b_f·M_f ≠ 0
# (means of two levels).
#
# `beta_update = :consistent` (hybrid only: :anisotropic with ε > 0; else InvalidInput): β_f follows the evaluated ln P
# (`beta_update!` in `evaluate!`), ln β_f = ln(2μ₀/(B²)‾_f) + (u_k + u_k+1)/2, the geometric face mean of P (∂ ln β_f/∂u =
# 1/2 for each level; u on the cut level and above is fixed); b_f and s_f stay frozen. The frozen default keeps 2μ₀ P̄/(B²)‾
# with the arithmetic mean (bit-identical to before); the two differ at the start by ln cosh(Δu_f/2) ≈ Δu_f²/8 in ln β.
# With r = (β*/β)^2p the maps α = w = (1 + r)^−1/2 and e = ε√(r/(1 + r)) have dα/d ln β = p r w³ and de/d ln β =
# −ε p √r (1 + r)^−3/2 (`model_maps!`: mad, med), so the rows gain D δ ln β, D = (0, α′ P⊥r̃, e′ P⊥G̃): the face Gram on
# (δr̃, δM̃, δ ln β) is K′ = [A C D]ᵀ[A C D] (`model_gradb`), exact in Jbal!, wnorm2, Aop! and wgrad! (JTfull! adds the
# ln β cotangent to δ ln P of the face's two levels) and in the column blocks (δ ln β is column-local: P's own rows,
# `addgram_modelb!`); the Fourier rows keep its ln β–ln β diagonal α′²|P⊥r̃|² + e′²|P⊥G̃|² as layer medians on the face
# mean of δu (`model_bdiag`), not the cross terms with (δr̃, δM̃). Each step logs p1/p50/p99 of ln β/β₀ and w; the end, Φ
# with β frozen at the returned state and at the start (`beta_check`: the solver lowering w rather than the residual).
#
# Reliability (`reliability = :logistic`, hybrid only, τ axis only; else InvalidInput): a fixed multiplier R_f on all rows
# of a face, Φ = Σ wf s_f² R_f² [(b·r)² + w²|P⊥r|² + ε²(1 − w²)|P⊥G|²], R_f = R_min + (1 − R_min)/(1 + 10^(−p (log10 τ_f −
# log10 τ_c))), log10 τ_f the mean of the axis values of the face's two levels (`reliability_factors`): constant data of
# the axis (a layer vector, no derivative terms), set once after the weights (`reliability!`: pr.wf ← wf R², pr.rel = R).
# Every consumer of wf (Φ, Jbal! rows through `wnorm2`, Aop!, wgrad!, the column blocks, the Fourier layer coefficients,
# the round-off floor, the RMS normaliser W) then carries R² exactly; the Fourier rows are per layer, so R² scales their
# coefficients exactly. `model_rows` returns R_f × the rows. info.weights keeps wf without R, with `rel` (R) and `rel_par`
# (log10 τ_c, p, R_min); reused weights and checkpoints need the same settings. `phi_parts` includes R²; `bands` does not
# (unweighted residuals). All pressure levels stay unknowns: above τ_c their rows weigh R_min²; the step regularisation of
# each ln P level is divided by its R² (`level_r2`; not part of Φ: the minimiser is unchanged; info.weights keeps ereg
# without it): without that, the unreliable levels that reliable rows of neighbouring columns reach through the common
# heights took steps of tens in ln P, weakly determined and nonlinear, and the no-cut solve did not converge.
#
# Vertical quadrature (`vertical_quadrature`): :trapezoid is the rule above, Δz_f = (h/2)(a_k + a_k+1) and the trapezoid
# of W a in Rz_f (h = Δ ln τ). :simpson4 (`simpson4!`, `simpson4_rows!`) integrates each interval on 4 substeps
# s_q = ln τ_k + θ_q h, θ_q = q/4, with the composite Simpson weights w_q = h (1, 4, 2, 4, 1)/12 and ln T, ln P linear in
# ln τ inside the interval (the end points are the level states, the 3 interior ones call the table): Δz_f = Σ w_q a_q
# (a = μτ/χ > 0 at every substep: the heights decrease strictly), and the vertical row on the same substeps and weights,
# Rz_f = Δu − Σ w_q W_q a_q, W_q = g ρ/P(q) − ℓ_q with ℓ = e^−u L_z linear in ln τ between the two levels. Jacobian: δa_q =
# −aχ_q δu_q, δu_q = (1 − θ) δu_k + θ δu_k+1, so δΔz_f = −(hqa δu_k + hqb δu_k+1) and δRz_f = δu_k+1 − δu_k − (rqa δu_k +
# rqb δu_k+1) + lqa e_k δL_z,k + lqb e_k+1 δL_z,k+1 with per-face coefficients of `evaluate!` (hqa = Σ w (1 − θ) aχ, lqa =
# Σ w (1 − θ) a, rqa = Σ w (1 − θ) [a g q (dr − 1) − W aχ + a ℓ_k], the θ twins): exact in Jop!, JTop!, the column blocks,
# and as layer medians in the Fourier rows. The column HSE start (`hse_tau!`) keeps its adaptive integrator; the solve
# rebuilds the heights from its ln P with the rule of the solve.
#
# Horizontal derivative (`horizontal_derivative`): :tau_surface is the chain-rule derivative along the τ surfaces above.
# :common_height (`common_height!`) differentiates at common geometrical heights: for node (k; j, i) at z = z_k,j,i each
# neighbour column n (i ± 1, j ± 1; periodic, x halos across ranks) is interpolated at z in its own monotonic height
# profile (all levels; bracket a with z_n[a] ≥ z ≥ z_n[a+1]) by the cubic Hermite rule in z with the slopes
# m_k = (f_k+1 − f_k−1)/(z_k+1 − z_k−1) (`herm3`; f = ln P and the field components), D_x f = (f_E(z) − f_W(z))/(2dx), D_y
# alike; a height above n's top or below its
# bottom holds n's end value with zero height derivative (as the camera-ray sampler; counted, "neighbour heights outside"
# in the log). R_x = −D_x ln P + e^−u L_x, the Cartesian balance (no W ∂x z term); J = (D_y B_z − ∂_z B_y, ∂_z B_x − D_x B_z,
# D_x B_y − D_y B_x)/μ₀ with ∂_z along the column, L = J × B, on the nodes; the face models take R̄x as r_x (no z̄ q_f
# term). Jacobian: δf_n(z) = Σ cf δ ln P_n[l] + Σ cz δz_n[l] + s δz over the four levels l of the stencil (levels at and
# above the cut move with it, `chnode`), s = df_n/dz at z (0 outside), so both columns' heights and ln P enter
# (`ch_jvp!`, `herm3` evaluated again from the state); the adjoint gathers the neighbours' terms column by column in a
# fixed order (`ch_jt!`: the same
# sums on any thread count or decomposition); the column blocks hold the node's own terms and the neighbours' rows through
# their brackets in the column (`ch_own`, `ch_nbrows!`); the Fourier rows take −∂_x(δu − s̄ δz) with s̄ the layer median of
# the four slopes in place of −W. The Hermite rule is C¹ in every input, so Φ has a continuous gradient where a node
# height crosses a neighbour level (with linear interpolation it jumps there, and on the Bifrost cube the Gauss–Newton
# steps stalled at such kinks: the one-sided gradient disagreed with differences of Φ by a factor 2–3).
# `:auto` (both; the default of the drivers): the new operators without a cut (k_c ≤ 2) on the τ axis with vertical
# columns, the old ones otherwise (bit-identical); the new ones are refused on the mass axis, in the inclined geometry
# and with polish, and :auto takes the old ones for a recorded solve (forward only).
#
# Step control (`step_control`): :cap scales a step over du_cap or dc_cap as a whole (before); :trust takes a step the caps
# would scale below cap_frac as outside the trust region and solves it again with μ raised (×4, from 1), as
# damping = :marquardt does, with the damping μ D of damping = :reg (D the shape of ereg, with the reliability 1/R² per
# level); :auto is :trust without a cut on the τ axis, :cap otherwise.
#
# Height reference (`height_reference`): slot 1 of each column is the height at the cut (:cut) or at the level nearest
# τ = 1 (:tau1); :auto, the default, is :tau1 without a cut (k_c ≤ 2), :cut otherwise (`resolve_reference`).
#
# Checkpoint and resume (`checkpoint`, `resume` of `solve_tau`): after every N-th accepted step (and when the stop file
# exists, tested on rank 0 at the end of every accepted step) the solver hands its state to a writer: u (ln P of every
# level), the slot-1 heights c, the heights above the cut relative to the cut (zrel), the frozen objective data (`wts`:
# wc, wf, ereg, the layer scales H, Δz, and sf, b_f, β₀ of the face models) and the step state (step, Φ, Φ₀, μ, the
# consecutive-step counts of both stop rules, the forcing tolerance, the :switch step). Resumed from that state the
# solve evaluates the same Φ at the same (u, c) and continues the step count: the same steps as without the break, to
# round-off (bitwise on the same ranks and threads). The stop-file test is a stat on rank 0 and one reduction per step.
module PoissonTau

using MPI, FFTW, LinearAlgebra, Printf, HDF5
import ..HSEMHS as H
using ..Slab
import ..Slab: xhalo
import ..HSEMHS: ParCtx, rank0, MU0
using ProgressMeter: Progress, next!, finish!
import ..PoissonZ: tbcast!, pcg!, newton_decrement

const LN10 = log(10.0)

"""ρ/P [s² m⁻²] at (ln T, ln P) and what the axis counts per unit length: χ₅₀₀ [m⁻¹], or ρ [kg m⁻³] on the mass axis."""
@inline function q_chi(tab, lT, lP, mass = false)
    r, _, c, _ = H.state(tab, lT, lP)
    return exp(r - lP), exp(mass ? r : c)
end

"""Value of a column quantity at log10 τ = L (linear in log10 τ; extrapolated from the end segments)."""
function interp_lt(v, lt, L)
    n = length(lt)
    k = clamp(searchsortedlast(lt, L), 1, n - 1)
    t = (L - lt[k]) / (lt[k+1] - lt[k])
    return (1 - t) * v[k] + t * v[k+1]
end

"""
Column on the τ grid, integrated down from the top: d ln P/d ln τ = g τ ρ/(χ P), dz/d ln τ = −τ/χ (z = 0 at log10 τ = 0).
With P = g m (m the column mass) this is d ln m/d ln τ = τ/(κ m), κ = χ/ρ, and dz = −dm/ρ, so heights strictly decrease.
The rise of ln P is not limited: below a hot-over-cool interface the low opacity of the cool layer genuinely requires
a large column mass per unit τ. Steps are limited by the slope at both ends (Heun), so that rise is resolved rather than
averaged over a whole level. Returns true, or false if the pressure leaves the EOS table (or the EOS fails) in some
interval; then lnP and z are NaN from that level down and the column is reported as failed.
`mass = true`: lt is log10 m and the same integration gives P = μ g m (exact: the slope of ln P is 1 at every substep)
and dz = −μ m/ρ d ln m.
"""
function hse_tau!(lnP, z, lT, lt, tab, g; mu = 1.0, mass = false, tape = nothing)
    nt = length(lt)
    tape === nothing || empty!(tape)
    τ1 = exp(LN10 * lt[1])
    lp = mass ? log(mu * g * τ1) : log(1e2)
    for _ in 1:(mass ? 0 : 200)                                    # top: P = g τ ρ/χ (κ constant above the top level)
        q, χ = q_chi(tab, lT[1], lp)
        new = log(mu * g * τ1 * q / χ) + lp
        abs(new - lp) < 1e-10 && break
        lp = 0.5 * lp + 0.5 * new
    end
    lnP[1] = lp
    lPmax = tab.Y[end] - 1.0
    rhs(lTs, lτ, l) = (s = q_chi(tab, lTs, l, mass); (mu * g * exp(lτ) * s[1] / s[2], -mu * exp(lτ) / s[2]))
    z[1] = 0.0
    isfinite(lp) || (lnP .= NaN; z .= NaN; return false)
    for k in 1:nt-1
        a, b = LN10 * lt[k], LN10 * lt[k+1]
        l = lnP[k]; zz = z[k]; x = a
        while x < b
            sx = (x - a) / (b - a)
            f1, g1 = rhs(lT[k] + (lT[k+1] - lT[k]) * sx, x, l)
            isfinite(f1) || (@views lnP[k+1:end] .= NaN; z[k+1:end] .= NaN; z .= NaN; return false)
            # The step must also be small for the slope at its end: across a hot-over-cool interval the slope can
            # rise ~1000x within one 0.1 dex level (κ drops with T), and a step sized from f1 alone then averaged a
            # huge f2 over the whole level (Δ ln P ≈ 21, P × 1e9 in one column of a 504² MURaM run).
            h = min(b - x, 0.05 / max(abs(f1), 1e-30))
            br = b - x <= 0.05 / max(abs(f1), 1e-30) ? 0x00 : 0x01        # which bound set h (min keeps the first on a tie)
            nq = 0
            local f2, g2
            while true
                sy = (x + h - a) / (b - a)
                f2, g2 = rhs(lT[k] + (lT[k+1] - lT[k]) * sy, x + h, l + h * f1)
                (isfinite(f2) && h * abs(f2) > 0.1 && h > 1e-9 * (b - a)) || break
                h /= 4; nq += 1
            end
            ln = l + h / 2 * (f1 + f2)
            if !isfinite(f2) || ln > lPmax                         # left the EOS table: the column fails
                @views lnP[k+1:end] .= NaN
                z .= NaN
                return false
            end
            tape === nothing || record!(tape, k, br, nq)
            l = ln; zz += h / 2 * (g1 + g2); x += h
        end
        lnP[k+1] = l; z[k+1] = zz
    end
    z .-= interp_lt(z, lt, 0.0)
    return true
end

"""
Shift columns so that P + B²/2μ₀ is equal at one height: `ref` (ln of that total pressure) when finite, else the global
median bottom total pressure. The median is not differentiable at the scale of a solver step once there are many columns
(they reorder around it), so an inversion fixes `ref` (`ColumnTauOptions(align_reference)`).
"""
function align_ptot!(par, z, lnP, lT, Bx, By, Bz, tab, g; ref = NaN)
    nt, ny, nx = size(z)
    lpt(k, j, i) = log(exp(lnP[k, j, i]) + (Bx[k, j, i]^2 + By[k, j, i]^2 + Bz[k, j, i]^2) / (2MU0))
    # one assignment: the threaded loop captures it (a reassigned captured variable is boxed, allocating at every use)
    lref = isfinite(ref) ? ref : gquantiles(par, [Float64[lpt(nt, j, i) for j in 1:ny, i in 1:nx][:]], 0.5)[1]
    nbelow = Threads.Atomic{Int}(0)
    @cols i j nx ny begin
        begin
            if lpt(nt, j, i) < lref                                # reference below the column: hydrostatic extrapolation
                q, _ = q_chi(tab, lT[nt, j, i], lnP[nt, j, i])
                zr = z[nt, j, i] - (lref - lpt(nt, j, i)) / (g * q)
                Threads.atomic_add!(nbelow, 1)
            else
                k = nt
                while k > 1 && lpt(k - 1, j, i) >= lref
                    k -= 1
                end
                zr = k == 1 ? z[1, j, i] :
                     z[k-1, j, i] + (z[k, j, i] - z[k-1, j, i]) * (lref - lpt(k - 1, j, i)) / (lpt(k, j, i) - lpt(k - 1, j, i))
            end
            @views z[:, j, i] .-= zr
        end
    end
    return exp(lref), gcount(par, nbelow[])
end

"""
log10 τ₅₀₀ (nt, ny, nx) on the mass axis `lm` from (ln T, ln P): dτ = (χ/ρ) m d ln m (trapezoid, as the heights), with
χ/ρ constant above the top level, τ₁ = (χ/ρ)₁ m₁, the closure of the τ axis. τ counts along the same line as m.
"""
logtau_mass(lT, lnP, lm, tab) = logtau_mass!(zeros(size(lT)), lT, lnP, lm, tab)

"""`logtau_mass` into `out` (nt, ny, nx)."""
function logtau_mass!(out, lT, lnP, lm, tab)
    nt, ny, nx = size(lT)
    @cols i j nx ny begin
        @inbounds begin
            r, _, c, _ = H.state(tab, lT[1, j, i], lnP[1, j, i])
            f = exp(c - r + LN10 * lm[1]); τ = f
            out[1, j, i] = log10(τ)
            for k in 2:nt
                r, _, c, _ = H.state(tab, lT[k, j, i], lnP[k, j, i])
                fn = exp(c - r + LN10 * lm[k])
                τ += (LN10 * lm[k] - LN10 * lm[k-1]) / 2 * (f + fn); f = fn
                out[k, j, i] = log10(τ)
            end
        end
    end
    return out
end

"""
Gauge: global mean z(τ = 1) = 0. Returns the shift subtracted. `logtau` (mass axis): log10 τ of every cell, on which each
column's z(τ = 1) is interpolated (the axis itself is log10 τ otherwise).
"""
function gauge!(par, z, lt, logtau = nothing)
    nt, ny, nx = size(z)
    zt1(j, i) = interp_lt(@view(z[:, j, i]), logtau === nothing ? lt : @view(logtau[:, j, i]), 0.0)
    s = gsum(par, sum(zt1(j, i) for j in 1:ny, i in 1:nx)) / (ny * par.NX)
    z .-= s
    return s
end

"""Every owned column by `hse_tau!` (threaded), recording into `tapes` (a matrix of HeunTape) unless it is `nothing`."""
function hse_columns!(lnP, z, lT, lt, tab, g, mu, mass, tapes, nfail, bar)
    nt, ny, nx = size(lT)
    # compile hse_tau! here, before the threads call it: compiled by several threads at once, Julia 1.12 at times kept
    # code calling its `rhs` closure dynamically (boxed results, ~30× the solve's allocations, for the whole session)
    nx * ny > 0 && precompile(Core.kwcall, (typeof((mu = mu, mass = mass, tape = tapes === nothing ? nothing : tapes[1, 1])),
                                            typeof(hse_tau!), typeof(@view(lnP[:, 1, 1])), typeof(@view(z[:, 1, 1])),
                                            typeof(@view(lT[:, 1, 1])), typeof(lt), typeof(tab), typeof(g)))
    @cols i j nx ny begin
        begin
            hse_tau!(@view(lnP[:, j, i]), @view(z[:, j, i]), @view(lT[:, j, i]), lt, tab, g; mu = mu, mass = mass,
                     tape = tapes === nothing ? nothing : tapes[j, i]) ||
                Threads.atomic_add!(nfail, 1)
            bar === nothing || next!(bar)                # (a disabled bar still allocates per call)
        end
    end
end

"""
Column HSE in τ for every owned column, aligned and gauged; `mu` = cos θ of the line of sight (τ is τ_LOS). Returns (lnP, z, nfailed, Pref_total, nbelow, nbad):
nfailed is the global number of columns whose pressure left the EOS table, nbad the global number of non-finite ln P;
when nbad > 0 the alignment and gauge are skipped (they would spread the NaNs) and every rank returns the same values,
so callers decide collectively. `mass = true`: lt is log10 m (along the line of sight), gauged on the τ computed from it.
`align_reference`: ln of the total pressure the columns are aligned on (`align_ptot!`), NaN for the median of this solve.
`lnP`, `z` (outputs) and `logtau` (scratch, mass axis), all (nt, ny, nx): caller buffers, allocated when not given.
"""
function column_hse_tau(par, lt, lT, Bx, By, Bz, tab, g; align = "ptot", align_reference = NaN, progress = false, mu = 1.0,
                        mass = false, rec = nothing, lnP = zeros(size(lT)), z = zeros(size(lT)), logtau = nothing)
    nt, ny, nx = size(lT)
    nfail = Threads.Atomic{Int}(0)
    bar = Progress(nx * ny; desc = "Column HSE, tau grid (this rank's columns) ", dt = 10, output = stdout,
                   enabled = progress)
    hse_columns!(lnP, z, lT, lt, tab, g, mu, mass, rec === nothing ? nothing : rec.tapes, nfail, progress ? bar : nothing)
    finish!(bar)
    nfailed = gcount(par, nfail[])
    nbad = gcount(par, count(!isfinite, lnP))
    nbad > 0 && return lnP, z, nfailed, NaN, 0, nbad
    rec === nothing || (rec.z_col .= z)                                # per-column heights before alignment and gauge
    rec === nothing || (rec.align_ref[] = align_reference)             # the fixed reference the derivatives hold, or NaN
    Pt, nb = align == "ptot" ? align_ptot!(par, z, lnP, lT, Bx, By, Bz, tab, g; ref = align_reference) : (NaN, 0)
    rec === nothing || (rec.z_al .= z)                                # aligned heights before the gauge
    mass && (logtau = logtau_mass!(logtau === nothing ? zeros(size(lT)) : logtau, lT, lnP, lt, tab))
    gauge!(par, z, lt, mass ? logtau : nothing)
    return lnP, z, nfailed, Pt, nb, 0
end

"""
Read a τ-grid input (IO/input-mhs-ltau.nc layout: log10tau500 (nt), x (NX), y (NY), temperature, B_x, B_y, B_z as h5py
(x, y, τ); or the make_tau_input.py layout with logtau500, x_m, y_m and h5py (τ, y, x)); this rank's x slab, Julia (τ, y, x).
Only x and y honour a units attribute; temperature and the field are read as K and T without conversion. A column-mass
input is the first layout with log10m (nm, `read_log10m`) in place of log10tau500. In the first layout the field may instead
be given in the observer's frame (`tau_field`), rotated to the local frame of the view (μ = `mu`, φ = `azimuth_deg`).
"""
function read_tau_input(par, path; xname = "x", yname = "y", mu = 1.0, azimuth_deg = 0.0)
    ir = owned_x(par)
    h5open(path, "r") do f
        if haskey(f, "log10tau500") || haskey(f, "log10m")
            for nm in (xname, yname)
                haskey(f, nm) || H.invalid("$path has no dataset \"$nm\" (τ-grid inputs carry x and y like the height-grid input)")
            end
            ax(nm) = (a = attributes(f[nm]); fac = haskey(a, "units") ? H.UNIT_FACTORS[:length][H.attr_string(read(a["units"]))] : 1.0;
                      Float64.(read(f[nm])) .* fac)
            rd(nm) = Float64.(f[nm][:, :, ir])
            lt = haskey(f, "log10tau500") ? read(f["log10tau500"]) : read_log10m(f)
            x, y = ax(xname), ax(yname)
            (length(x), length(y)) == (size(f["temperature"], 3), size(f["temperature"], 2)) ||
                H.invalid("$path: x, y lengths $((length(x), length(y))) do not match temperature $(size(f["temperature"]))")
            return lt, x, y, rd("temperature"), tau_field(par, f, path, rd, mu, azimuth_deg)...
        else
            rz(nm) = permutedims(Float64.(f[nm][ir, :, :]), (3, 2, 1))
            return read(f["logtau500"]), read(f["x_m"]), read(f["y_m"]), rz("T"), rz("Bx"), rz("By"), rz("Bz")
        end
    end
end

"""
log10 m [kg m⁻²] of a column-mass input: dataset log10m, SI unless its `units` attribute (of m) says g cm⁻²
(1 g cm⁻² = 10 kg m⁻²). An unknown unit is an error: a wrong factor would silently scale every pressure.
"""
function read_log10m(f)
    a = attributes(f["log10m"])
    u = haskey(a, "units") ? H.attr_string(read(a["units"])) : "kg m-2"
    off = u in ("kg m-2", "kg/m2", "kg/m^2", "kg m^-2") ? 0.0 : u in ("g cm-2", "g/cm2", "g/cm^2", "g cm^-2") ? 1.0 :
          H.invalid("log10m: unknown units \"$u\" (kg m-2 or g cm-2)")
    return Float64.(read(f["log10m"])) .+ off
end

const LOCAL_FIELD = ("B_x", "B_y", "B_z")
const LOS_FIELD = ("B_los", "B_perp", "B_azimuth")
const ANGLE_UNITS = Dict("deg" => π / 180, "degree" => π / 180, "degrees" => π / 180, "rad" => 1.0, "radian" => 1.0, "radians" => 1.0)

"""`:local` or `:los`: which set of field datasets an input holds (`tau_field`); refuses a file with both, or with neither."""
function field_frame(f, path)
    loc, los = all(nm -> haskey(f, nm), LOCAL_FIELD), any(nm -> haskey(f, nm), LOS_FIELD)
    loc && los && H.invalid("$path has both B_x, B_y, B_z and B_los, B_perp, B_azimuth: give the field once")
    loc && return :local
    all(nm -> haskey(f, nm), LOS_FIELD) && return :los
    los && H.invalid("$path: B_los, B_perp and B_azimuth go together; it has only $(join(filter(nm -> haskey(f, nm), LOS_FIELD), ", "))")
    H.invalid("$path has no field: give B_x, B_y, B_z (local frame) or B_los, B_perp, B_azimuth (observer's frame)")
end

"""
The field of a τ-grid or column-mass input on this rank's slab, (Bx, By, Bz) [T] in the local frame (x, y horizontal, z
vertical): `B_x`, `B_y`, `B_z` as stored (T); or, in the observer's frame, `B_los` (positive toward the observer) and
`B_perp` (≥ 0) in T (or G with a units attribute) and `B_azimuth` (units attribute deg or rad, required; counterclockwise
on the sky from the image of the local +x axis, disambiguated), rotated by `los_to_local` for the view (μ, φ).
"""
function tau_field(par, f, path, rd, mu, azimuth_deg)
    field_frame(f, path) == :local && return rd("B_x"), rd("B_y"), rd("B_z")
    function strength(nm)
        a = attributes(f[nm])
        fac = haskey(a, "units") ? H.unit_factor(f[nm], :field, nm) : 1.0
        return rd(nm) .* fac
    end
    a = attributes(f["B_azimuth"])
    haskey(a, "units") || H.invalid("$path: B_azimuth needs a units attribute (deg or rad)")
    u = H.attr_string(read(a["units"]))
    haskey(ANGLE_UNITS, u) || H.invalid("$path: B_azimuth unit \"$u\" is not deg or rad")
    Blos, Bperp, chi = strength("B_los"), strength("B_perp"), rd("B_azimuth") .* ANGLE_UNITS[u]
    nbad = gcount(par, count(v -> !(v >= 0), Bperp) + count(!isfinite, Blos) + count(!isfinite, chi))
    nbad == 0 || H.invalid("$path: $nbad values of B_perp negative or of B_los, B_perp, B_azimuth not finite")
    return H.los_to_local(Blos, Bperp, chi, mu, azimuth_deg)
end

"""Global (NX, NY, nt) of a τ-grid or column-mass input file."""
function tau_input_size(path)
    h5open(path, "r") do f
        if haskey(f, "log10tau500") || haskey(f, "log10m")
            s = size(f["temperature"]); return s[3], s[2], s[1]
        else
            s = size(f["T"]); return s[1], s[2], s[3]
        end
    end
end

# ======================================================================================================================
# direct Poisson solve on the τ grid
# ======================================================================================================================
mutable struct TP
    par::ParCtx; S::SlabFFT
    tab::H.EOSTable; g::Float64
    nt::Int; kc::Int; n1::Int; ny::Int; nx::Int     # n1 nodes k = kc … nt; slot 1 = c, slots 2…n1 = ln P at k > kc
    dx::Float64; dy::Float64
    lτ::Vector{Float64}; dl::Vector{Float64}
    lT::Array{Float64,3}; Bx::Array{Float64,3}; By::Array{Float64,3}; Bz::Array{Float64,3}
    zrel::Array{Float64,3}                          # z_k − z_kc of the fixed levels k ≤ kc
    z::Array{Float64,3}
    Lx::Array{Float64,3}; Ly::Array{Float64,3}; Lz::Array{Float64,3}
    a::Array{Float64,3}; aχ::Array{Float64,3}; q::Array{Float64,3}
    W::Array{Float64,3}; dw::Array{Float64,3}
    lx::Array{Float64,3}; ly::Array{Float64,3}
    Rx::Array{Float64,3}; Ry::Array{Float64,3}; Rz::Array{Float64,3}
    wc::Vector{Float64}; wf::Vector{Float64}; ereg::Vector{Float64}
    Q::Matrix{ComplexF64}; Qt::Matrix{ComplexF64}; λ::Vector{Float64}; s2::Vector{Float64}
    Yh::Matrix{ComplexF64}
    px::Array{Float64,3}; pXx::Array{Float64,3}; pYx::Array{Float64,3}
    py::Array{Float64,3}; pXy::Array{Float64,3}; pYy::Array{Float64,3}
    zζ::Array{Float64,3}; zX::Array{Float64,3}; zY::Array{Float64,3}; zden::Array{Float64,3}
    mu::Float64; tx::Float64; ty::Float64           # μ = cos θ; slant t (0, 0 unless inclined)
    vert::Bool                                      # inclined: vertical-balance column residual (D0)
    vq::Array{Float64,3}; vd::Array{Float64,3}      # per interval: t·R̄_h and Δz (vertical balance)
    prec::Symbol                                    # :fourier (layer-median modes), :block (exact column blocks, D3b) or
                                                    # :hybrid (column blocks + the Fourier modes with |k| ≤ klow, D3c)
    blk::Array{Float64,4}                           # :block, :hybrid: Cholesky factors L of the column blocks, (n1, n1, ny, nx)
    wk::Vector{Float64}                             # per T column: 1 for the modes the Fourier part acts on, else 0
    dlm::Array{Float64,3}                           # :block, :hybrid: diag(JᵀWJ), set by colblocks! (Marquardt damping)
    mlm::Float64                                    # Marquardt damping: the operator adds mlm · dlm
    fdamp::Bool                                     # :hybrid: the Fourier part includes mlm × the layer medians of dlm
    mass::Bool                                      # the axis is log10 m: a = μ m/ρ (else log10 τ: a = μ τ/χ)
    tmp::Vector{Array{Float64,3}}                   # scratch (n1, ny, nx) of the operator kernels, see `scratch`
    bufs::Dict{Symbol,Array{Float64,3}}             # named scratch of the residual kernels and their adjoints, see `buf`
    kref::Int                                       # level whose height is slot 1 (kref ≥ kc; kc: the cut height, `href`)
    bal::Symbol                                     # balance model: :legacy | :full (face residuals, see the header)
    sf::Array{Float64,3}                            # :full, per face (n1, ny, nx; row n1 unused): s_f = Δz_f of the start
    Fx::Array{Float64,3}; Fy::Array{Float64,3}; Fz::Array{Float64,3}   # :full: r̃_f per face
    fr::Array{Float64,3}; fq::Array{Float64,3}      # :full: s_f/Δz_f and Rz_f/Δz_f per face (the δΔz terms)
    zbx::Array{Float64,3}; zby::Array{Float64,3}    # :full: z̄x_f, z̄y_f (∂z/∂x|_τ, ∂z/∂y|_τ of the face's two levels, mean)
    mk::Vector{Array{Float64,3}}                    # withM, per level: e L_ζ, e L_X, e L_Y (x, y, z each; δ(eL) = e δL − eL δu), e L
    Mx::Array{Float64,3}; My::Array{Float64,3}; Mz::Array{Float64,3}   # withM: M̃_f = s_f (e L)‾_f per face
    bfx::Array{Float64,3}; bfy::Array{Float64,3}; bfz::Array{Float64,3}; beta::Array{Float64,3}   # withM, fixed: b_f, β_f
    mal::Array{Float64,3}; mcc::Array{Float64,3}; mee::Array{Float64,3}   # withM: the face maps α_f, c_f, e_f (`model_maps!`)
    mpar::NTuple{4,Float64}                         # suppress_beta_star, aniso_p, aniso_beta_star, aniso_eps
    bup::Bool                                       # beta_update = :consistent: β_f from the evaluated ln P (`beta_update!`)
    lbf::Array{Float64,3}                           # bup, fixed: ln(2μ₀/(B²)‾_f) per face (Inf where |B̄| ≤ 1e-30 T: β = Inf)
    beta0::Array{Float64,3}                         # bup: β_f of the start (diagnostics, `beta_stats`)
    mad::Array{Float64,3}; med::Array{Float64,3}    # bup: dα/d ln β, de/d ln β per face (`model_maps!`)
    rel::Vector{Float64}                            # reliability R_f per face (n1 − 1; ones unless `reliability!`; wf carries R²)
    sq::Bool                                        # vertical_quadrature = :simpson4 (else the trapezoid; `simpson4!`)
    hqa::Array{Float64,3}; hqb::Array{Float64,3}    # sq, per face: δΔz_f = −(hqa δu_k + hqb δu_k+1)
    rqa::Array{Float64,3}; rqb::Array{Float64,3}    # sq, per face: δRz_f = δu_k+1 − δu_k − (rqa δu_k + rqb δu_k+1) + …
    lqa::Array{Float64,3}; lqb::Array{Float64,3}    # sq, per face: … + lqa e_k δL_z,k + lqb e_k+1 δL_z,k+1 (∫ a weights)
    ch::Bool                                        # horizontal_derivative = :common_height (`common_height!`)
    chk::Vector{Array{Float64,3}}                   # ch, per node and neighbour E, W, N, S: bracket level a (an integer; 0 above, nt below)
    nout::Vector{Int}                               # ch: global counts of neighbour heights above the top, below the bottom
end

"""Named scratch array of size `dims` (allocated on first use and reused; contents undefined on entry). Each kernel uses
its own names, so a kernel's buffers survive the kernels it calls."""
function buf(pr::TP, name::Symbol, dims::Vararg{Int,3})
    a = get(pr.bufs, name, nothing)
    if a === nothing || size(a) != dims
        a = Array{Float64,3}(undef, dims); pr.bufs[name] = a
    end
    return a
end

"""`buf` filled with zeros (threaded)."""
zbuf(pr::TP, name::Symbol, dims::Vararg{Int,3}) = tmap!(() -> 0.0, buf(pr, name, dims...))

"""Scratch array number `s` (n1, ny, nx) of the operator kernels: allocated on first use, then reused (contents
undefined on entry). Slots: Aop! 1–3, Jop! 4–7, JTop! 8–13, vertical_weights 14–15."""
function scratch(pr::TP, s::Int)
    while length(pr.tmp) < s
        push!(pr.tmp, zeros(pr.n1, pr.ny, pr.nx))
    end
    return pr.tmp[s]
end

const BALANCE_MODELS = (:legacy, :full, :suppressed, :anisotropic)

inclined(pr::TP) = pr.tx != 0 || pr.ty != 0
vertical(pr::TP) = pr.vert && inclined(pr)
faces(pr::TP) = pr.bal != :legacy                  # a face model (:full, :suppressed, :anisotropic)
withM(pr::TP) = pr.bal in (:suppressed, :anisotropic)   # a face model that weights G and M differently

node(pr, m) = pr.kc + m - 1
"""Node of the reference level whose height is unknown slot 1 (1: the cut level)."""
href(pr) = pr.kref - pr.kc + 1

"""o .= A[ks, :, :] for a (k, j, i) array (threaded; a plain `A[ks, :, :]` runs on one thread)."""
function levels!(o, A, ks)
    nj, ni = size(A, 2), size(A, 3); k0 = first(ks) - 1
    @cols i j ni nj begin
        @inbounds for m in eachindex(ks)
            o[m, j, i] = A[k0+m, j, i]
        end
    end
    return o
end

"""∂f/∂z down each column (centred in level index, one-sided at the ends), z top first."""
function dzcol!(o, f, z)
    nt, ny, nx = size(f)
    @cols i j nx ny begin
        @inbounds begin
            o[1, j, i] = (f[1, j, i] - f[2, j, i]) / (z[1, j, i] - z[2, j, i])
            o[nt, j, i] = (f[nt-1, j, i] - f[nt, j, i]) / (z[nt-1, j, i] - z[nt, j, i])
            for k in 2:nt-1
                o[k, j, i] = (f[k-1, j, i] - f[k+1, j, i]) / (z[k-1, j, i] - z[k+1, j, i])
            end
        end
    end
    return o
end

"""
J×B on the τ levels at heights z: ∂_ray along the column, ∂/∂x|_z = ∂/∂x|_τ − ∂_x z|_τ ∂_ray, and
∂/∂z|_(x,y) = ∂_ray − t·∇_h|_z (= ∂_ray for vertical columns). Returns the ray derivatives of Bx, By, Bz and ∂z/∂x|_τ,
∂z/∂y|_τ for the Jacobian.
"""
function lorentz_tau!(pr::TP)
    z = pr.z; par = pr.par; tx = pr.tx; ty = pr.ty; sl = inclined(pr); dims = size(z)
    zx = sddx!(buf(pr, :lt_zx, dims...), z, pr.dx, par); zy = sddy!(buf(pr, :lt_zy, dims...), z, pr.dy)
    function d(B, nz, nx_, ny_, nv)
        fz = dzcol!(buf(pr, nz, dims...), B, z); fx = sddx!(buf(pr, nx_, dims...), B, pr.dx, par)
        fy = sddy!(buf(pr, ny_, dims...), B, pr.dy)
        tmap!((a, b, c) -> a - b * c, fx, fx, zx, fz); tmap!((a, b, c) -> a - b * c, fy, fy, zy, fz)
        return fx, fy, sl ? tmap!((a, b, c) -> a - tx * b - ty * c, buf(pr, nv, dims...), fz, fx, fy) : fz, fz
    end
    (Bxx, Bxy, Bxv, Bxz) = d(pr.Bx, :lt_xz, :lt_xx, :lt_xy, :lt_xv)
    (Byx, Byy, Byv, Byz) = d(pr.By, :lt_yz, :lt_yx, :lt_yy, :lt_yv)
    (Bzx, Bzy, Bzv, Bzz) = d(pr.Bz, :lt_zz, :lt_zxx, :lt_zyy, :lt_zv)
    Bx, By, Bz = pr.Bx, pr.By, pr.Bz
    Threads.@threads for idx in eachindex(z)
        @inbounds begin
            Jx = (Bzy[idx] - Byv[idx]) / MU0; Jy = (Bxv[idx] - Bzx[idx]) / MU0; Jz = (Byx[idx] - Bxy[idx]) / MU0
            pr.Lx[idx] = Jy * Bz[idx] - Jz * By[idx]; pr.Ly[idx] = Jz * Bx[idx] - Jx * Bz[idx]
            pr.Lz[idx] = Jx * By[idx] - Jy * Bx[idx]
        end
    end
    return Bxz, Byz, Bzz, zx, zy
end

"""State, residuals and Jacobian coefficients at (u, c); u holds ln P of all levels (k ≤ kc fixed). Returns (Φ, bad):
bad = the global number of cells whose state is outside the table (Φ = Inf then); `eos_cells` lists them. ∂ln ρ/∂ln P
and ∂ln χ/∂ln P are those of the table interpolant (`state_d`)."""
function evaluate!(pr::TP, u, c)
    nt, kc, n1, ny, nx = pr.nt, pr.kc, pr.n1, pr.ny, pr.nx
    bad = Threads.Atomic{Int}(0); g = pr.g; sq = pr.sq; chd = pr.ch
    ρu = buf(pr, :ev_ru, n1, ny, nx)
    sw = simpson_bufs(pr)                                          # sq: Δz_f and the parts of the rows (else empty)
    @cols i j nx ny begin
        @inbounds begin
            for m in 1:n1
                k = node(pr, m); lT = pr.lT[k, j, i]; lp = u[k, j, i]
                r, _, c0, _, dr, _, _, _, dc, _ = H.state_d(pr.tab, lT, lp)
                pr.mass && (c0 = r; dc = dr)               # the axis counts mass: ρ in the place of χ
                isfinite(r + c0 + dr + dc) || (Threads.atomic_add!(bad, 1); r = 0.0; dr = 1.0; c0 = dc = 0.0)
                pr.q[m, j, i] = exp(r - lp); ρu[m, j, i] = dr
                a = pr.mu * exp(pr.lτ[k] - c0); pr.a[m, j, i] = a; pr.aχ[m, j, i] = a * dc
            end
            sq && (simpson4!(pr, u, ρu, sw, j, i) || Threads.atomic_add!(bad, 1))
            pr.z[pr.kref, j, i] = c[j, i]                 # down from the reference level, up from it to the cut
            for m in href(pr):n1-1
                k = node(pr, m)
                pr.z[k+1, j, i] = pr.z[k, j, i] - (sq ? sw[1][m, j, i] : pr.dl[k] / 2 * (pr.a[m, j, i] + pr.a[m+1, j, i]))
            end
            for m in href(pr)-1:-1:1
                k = node(pr, m)
                pr.z[k, j, i] = pr.z[k+1, j, i] + (sq ? sw[1][m, j, i] : pr.dl[k] / 2 * (pr.a[m, j, i] + pr.a[m+1, j, i]))
            end
            for k in 1:kc-1
                pr.z[k, j, i] = pr.z[kc, j, i] + pr.zrel[k, j, i]
            end
        end
    end
    nbad = gcount(pr.par, bad[]); nbad > 0 && return Inf, nbad
    chd && return evaluate_ch!(pr, u, ρu, sw)
    Bxz, Byz, Bzz, zxf, zyf = lorentz_tau!(pr)
    tx = pr.tx; ty = pr.ty; sl = inclined(pr); mm = withM(pr); mk = pr.mk
    @cols i j nx ny begin
        @inbounds for m in 1:n1
            k = node(pr, m); e = exp(-u[k, j, i]); bx = pr.Bx[k, j, i]; by = pr.By[k, j, i]; bz = pr.Bz[k, j, i]
            xz = Bxz[k, j, i]; yz = Byz[k, j, i]; zz = Bzz[k, j, i]; sx = zxf[k, j, i]; sy = zyf[k, j, i]
            cr(a1, a2, a3) = (a2 * bz - a3 * by, a3 * bx - a1 * bz, a1 * by - a2 * bx)
            # δL per unit ζ (relative change of the column spacing), X = ∂_xδz, Y = ∂_yδz: δJ from δ(∂_x, ∂_y, ∂_z)B
            # (inclined: ∂_z = (1 + t·∇z) ∂_ray − t·∂_h|_τ); the column balance uses the ray component n(L) = L_z + t·L_h
            if sl
                s = 1 + tx * sx + ty * sy
                Lζ = cr((sy * zz + s * yz) / MU0, (-s * xz - sx * zz) / MU0, (sx * yz - sy * xz) / MU0)
                LX = cr(-tx * yz / MU0, (tx * xz + zz) / MU0, -yz / MU0)
                LY = cr((-zz - ty * yz) / MU0, ty * xz / MU0, xz / MU0)
                nζ = Lζ[3] + tx * Lζ[1] + ty * Lζ[2]; nX = LX[3] + tx * LX[1] + ty * LX[2]; nY = LY[3] + tx * LY[1] + ty * LY[2]
            else
                Lζ = cr((sy * zz + yz) / MU0, (-xz - sx * zz) / MU0, (sx * yz - sy * xz) / MU0)
                LX = cr(0.0, zz / MU0, -yz / MU0); LY = cr(-zz / MU0, 0.0, xz / MU0)
                nζ = Lζ[3]; nX = LX[3]; nY = LY[3]
            end
            pr.px[m, j, i] = e * (Lζ[1] + sx * nζ); pr.pXx[m, j, i] = e * (LX[1] + sx * nX); pr.pYx[m, j, i] = e * (LY[1] + sx * nY)
            pr.py[m, j, i] = e * (Lζ[2] + sy * nζ); pr.pXy[m, j, i] = e * (LX[2] + sy * nX); pr.pYy[m, j, i] = e * (LY[2] + sy * nY)
            ea = sq ? e : e * pr.a[m, j, i]                # sq: the ∫ a weights of the face (lqa, lqb) carry a
            pr.zζ[m, j, i] = ea * nζ; pr.zX[m, j, i] = ea * nX; pr.zY[m, j, i] = ea * nY
            pr.zden[m, j, i] = k < nt ? pr.z[k-1, j, i] - pr.z[k+1, j, i] : pr.z[nt-1, j, i] - pr.z[nt, j, i]
            if mm                                                  # M = eL: the pure Lorentz coefficients and e L
                for a in 1:3
                    mk[a][m, j, i] = e * Lζ[a]; mk[3+a][m, j, i] = e * LX[a]; mk[6+a][m, j, i] = e * LY[a]
                end
                mk[10][m, j, i] = e * pr.Lx[k, j, i]; mk[11][m, j, i] = e * pr.Ly[k, j, i]; mk[12][m, j, i] = e * pr.Lz[k, j, i]
            end
        end
    end
    un = levels!(buf(pr, :ev_un, n1, ny, nx), u, kc:nt); zn = levels!(buf(pr, :ev_zn, n1, ny, nx), pr.z, kc:nt)
    ux = sddx!(buf(pr, :ev_ux, n1, ny, nx), un, pr.dx, pr.par); uy = sddy!(buf(pr, :ev_uy, n1, ny, nx), un, pr.dy)
    zx = sddx!(buf(pr, :ev_zx, n1, ny, nx), zn, pr.dx, pr.par); zy = sddy!(buf(pr, :ev_zy, n1, ny, nx), zn, pr.dy)
    @cols i j nx ny begin
        @inbounds begin
            for m in 1:n1
                k = node(pr, m); e = exp(-u[k, j, i]); q = pr.q[m, j, i]; a = pr.a[m, j, i]
                Ln = sl ? pr.Lz[k, j, i] + tx * pr.Lx[k, j, i] + ty * pr.Ly[k, j, i] : pr.Lz[k, j, i]
                W = g * q - Ln * e
                dW = g * q * (ρu[m, j, i] - 1) + Ln * e
                pr.W[m, j, i] = W; pr.dw[m, j, i] = dW * a - W * pr.aχ[m, j, i]
                pr.Rx[m, j, i] = -ux[m, j, i] - W * zx[m, j, i] + pr.Lx[k, j, i] * e
                pr.Ry[m, j, i] = -uy[m, j, i] - W * zy[m, j, i] + pr.Ly[k, j, i] * e
                pr.lx[m, j, i] = -zx[m, j, i] * dW - pr.Lx[k, j, i] * e
                pr.ly[m, j, i] = -zy[m, j, i] * dW - pr.Ly[k, j, i] * e
            end
            sq ? simpson4_rows!(pr, u, sw, j, i) : vertical_rows!(pr, u, j, i)
            if vertical(pr)
                for f in 1:n1-1
                    k = node(pr, f)
                    q = 0.5 * (tx * (pr.Rx[f, j, i] + pr.Rx[f+1, j, i]) + ty * (pr.Ry[f, j, i] + pr.Ry[f+1, j, i]))
                    d = pr.z[k, j, i] - pr.z[k+1, j, i]
                    pr.vq[f, j, i] = q; pr.vd[f, j, i] = d
                    pr.Rz[f, j, i] -= d * q
                end
            end
        end
    end
    faces(pr) && face_residuals!(pr)
    pr.bup && beta_update!(pr, u)
    return phi(pr), 0
end

"""Rz_f = Δu − ∫ W a d ln τ of each face of column (j, i) by the trapezoid (W, a at the levels)."""
@inline function vertical_rows!(pr::TP, u, j, i)
    @inbounds for f in 1:pr.n1-1
        k = node(pr, f)
        pr.Rz[f, j, i] = u[k+1, j, i] - u[k, j, i] - pr.dl[k] / 2 * (pr.W[f, j, i] * pr.a[f, j, i] + pr.W[f+1, j, i] * pr.a[f+1, j, i])
    end
    return nothing
end

const SIMPSON4 = (1.0, 4.0, 2.0, 4.0, 1.0) ./ 12        # composite Simpson on 4 substeps, × the interval length h

"""Buffers of `simpson4!` (Δz_f, ∫ g ρ/P a, the two row parts, the three aχ moments), each (n1, ny, nx) with sq, empty
otherwise (taken before the threaded loops: `buf` is not thread-safe on first use)."""
function simpson_bufs(pr::TP)
    d = pr.sq ? (pr.n1, pr.ny, pr.nx) : (0, 0, 0)
    return (buf(pr, :sq_dz, d...), buf(pr, :sq_ig, d...), buf(pr, :sq_pa, d...), buf(pr, :sq_pb, d...), buf(pr, :sq_caa, d...),
            buf(pr, :sq_cab, d...), buf(pr, :sq_cbb, d...))
end

"""
sq, column (j, i) (`evaluate!`, after the level states): per face f (levels k, k + 1, h = Δ ln τ) the composite Simpson
rule on 4 substeps s_q = ln τ_k + θ_q h, θ_q = q/4, weights h (1, 4, 2, 4, 1)/12, with ln T and ln P linear in ln τ
inside the interval (the end points are the level states): Δz_f = Σ w_q a_q (a = μτ/χ > 0 at every substep, so the
heights decrease strictly) into `sdz`, and the coefficients of δΔz_f = −(hqa δu_k + hqb δu_k+1), hqa = Σ w (1 − θ) aχ,
hqb = Σ w θ aχ (δa_q = −aχ_q δu_q, δu_q = (1 − θ) δu_k + θ δu_k+1); the parts of the vertical row that do not need the
Lorentz force, for `simpson4_rows!`: ∫ g ρ/P a, Σ w (1 − θ) [a g q (dr − 1) − g q aχ] and its θ twin, Σ w (1 − θ)² aχ,
Σ w (1 − θ) θ aχ, Σ w θ² aχ, and lqa = Σ w (1 − θ) a, lqb = Σ w θ a. False if a substep state is outside the table.
"""
@inline function simpson4!(pr::TP, u, ρu, sw, j, i)
    g = pr.g; tab = pr.tab; ok = true; sdz, Ig, Pa, Pb, Caa, Cab, Cbb = sw
    @inbounds for f in 1:pr.n1-1
        k = node(pr, f); h = pr.dl[k]; lT0 = pr.lT[k, j, i]; lT1 = pr.lT[k+1, j, i]; u0 = u[k, j, i]; u1 = u[k+1, j, i]
        dz = 0.0; ig = 0.0; pa = 0.0; pb = 0.0; caa = 0.0; cab = 0.0; cbb = 0.0; ea = 0.0; eb = 0.0
        for s in 0:4
            θ = s / 4; w = h * SIMPSON4[s+1]
            if s == 0 || s == 4
                m = s == 0 ? f : f + 1
                qq = pr.q[m, j, i]; dr = ρu[m, j, i]; a = pr.a[m, j, i]; ax = pr.aχ[m, j, i]
            else
                lp = u0 + θ * (u1 - u0)
                r, _, c0, _, dr, _, _, _, dc, _ = H.state_d(tab, lT0 + θ * (lT1 - lT0), lp)
                pr.mass && (c0 = r; dc = dr)
                isfinite(r + c0 + dr + dc) || (ok = false; r = 0.0; dr = 1.0; c0 = dc = 0.0)
                qq = exp(r - lp); a = pr.mu * exp(pr.lτ[k] + θ * h - c0); ax = a * dc
            end
            gq = g * qq; t1 = a * gq * (dr - 1) - gq * ax
            dz += w * a; ig += w * gq * a
            pa += w * (1 - θ) * t1; pb += w * θ * t1
            caa += w * (1 - θ)^2 * ax; cab += w * (1 - θ) * θ * ax; cbb += w * θ^2 * ax
            ea += w * (1 - θ) * a; eb += w * θ * a
        end
        sdz[f, j, i] = dz; Ig[f, j, i] = ig; Pa[f, j, i] = pa; Pb[f, j, i] = pb
        Caa[f, j, i] = caa; Cab[f, j, i] = cab; Cbb[f, j, i] = cbb
        pr.hqa[f, j, i] = caa + cab; pr.hqb[f, j, i] = cab + cbb; pr.lqa[f, j, i] = ea; pr.lqb[f, j, i] = eb
    end
    f = pr.n1; pr.hqa[f, j, i] = pr.hqb[f, j, i] = pr.lqa[f, j, i] = pr.lqb[f, j, i] = 0.0
    return ok
end

"""
sq, column (j, i), after the Lorentz force: the vertical rows on the substeps of `simpson4!`, W_q = g ρ/P(q) − ℓ_q with
ℓ = e^−u L_z linear in ln τ between the levels (ℓ_q = (1 − θ) ℓ_k + θ ℓ_k+1): Rz_f = Δu − Σ w_q W_q a_q = Δu − ∫ g ρ/P a +
lqa ℓ_k + lqb ℓ_k+1, and δRz_f = δu_k+1 − δu_k − (rqa δu_k + rqb δu_k+1) + lqa e_k δL_z,k + lqb e_k+1 δL_z,k+1 with
rqa = Σ w (1 − θ) [a g q (dr − 1) − W aχ + a ℓ_k], rqb its θ twin with ℓ_k+1 (δℓ = −ℓ δu + e δL_z).
"""
@inline function simpson4_rows!(pr::TP, u, sw, j, i)
    _, Ig, Pa, Pb, Caa, Cab, Cbb = sw
    @inbounds for f in 1:pr.n1-1
        k = node(pr, f)
        l0 = pr.Lz[k, j, i] * exp(-u[k, j, i]); l1 = pr.Lz[k+1, j, i] * exp(-u[k+1, j, i])
        ea = pr.lqa[f, j, i]; eb = pr.lqb[f, j, i]
        pr.Rz[f, j, i] = u[k+1, j, i] - u[k, j, i] - Ig[f, j, i] + ea * l0 + eb * l1
        pr.rqa[f, j, i] = Pa[f, j, i] + Caa[f, j, i] * l0 + Cab[f, j, i] * l1 + ea * l0
        pr.rqb[f, j, i] = Pb[f, j, i] + Cab[f, j, i] * l0 + Cbb[f, j, i] * l1 + eb * l1
    end
    f = pr.n1; pr.rqa[f, j, i] = pr.rqb[f, j, i] = 0.0
    return nothing
end

"""
ch, the rest of `evaluate!` after the heights (`ρu`, `sw` its level and Simpson buffers): the horizontal residuals and the
Lorentz force at common heights (`common_height!`), W, the vertical rows (`simpson4_rows!` or the trapezoid), lx, ly =
−e^−u L_x, −e^−u L_y (the δu terms of R_x, R_y), ζ's denominators, withM e L; then the face rows (z̄ = 0) and β.
"""
function evaluate_ch!(pr::TP, u, ρu, sw)
    n1, nt, ny, nx = pr.n1, pr.nt, pr.ny, pr.nx; g = pr.g; mm = withM(pr); mk = pr.mk; sq = pr.sq
    common_height!(pr, u)
    @cols i j nx ny begin
        @inbounds begin
            for m in 1:n1
                k = node(pr, m); e = exp(-u[k, j, i]); q = pr.q[m, j, i]; a = pr.a[m, j, i]; Ln = pr.Lz[k, j, i]
                W = g * q - Ln * e
                dW = g * q * (ρu[m, j, i] - 1) + Ln * e
                pr.W[m, j, i] = W; pr.dw[m, j, i] = dW * a - W * pr.aχ[m, j, i]
                pr.lx[m, j, i] = -pr.Lx[k, j, i] * e; pr.ly[m, j, i] = -pr.Ly[k, j, i] * e
                pr.zden[m, j, i] = k < nt ? pr.z[k-1, j, i] - pr.z[k+1, j, i] : pr.z[nt-1, j, i] - pr.z[nt, j, i]
                if mm
                    mk[10][m, j, i] = e * pr.Lx[k, j, i]; mk[11][m, j, i] = e * pr.Ly[k, j, i]; mk[12][m, j, i] = e * pr.Lz[k, j, i]
                end
            end
            sq ? simpson4_rows!(pr, u, sw, j, i) : vertical_rows!(pr, u, j, i)
        end
    end
    faces(pr) && face_residuals!(pr)
    pr.bup && beta_update!(pr, u)
    return phi(pr), 0
end

"""Value of neighbour `d` (1 E = i + 1, 2 W = i − 1, 3 N = j + 1, 4 S = j − 1; 0 the column (j, i) itself) of column (j, i)
at index k of A (k, j, i); `h` (k, j, 2) its x halos (plane 1 left of i = 1, plane 2 right of i = nx), y periodic."""
@inline nbv(A, h, k, j, i, d, nx, ny) =
    @inbounds d == 1 ? (i == nx ? h[k, j, 2] : A[k, j, i+1]) : d == 2 ? (i == 1 ? h[k, j, 1] : A[k, j, i-1]) :
              d == 3 ? A[k, j == ny ? 1 : j + 1, i] : d == 4 ? A[k, j == 1 ? ny : j - 1, i] : A[k, j, i]

"""The x halos of A (k, j, i) into `h` (k, j, 2) (`xhalo` with `tags`: no allocation on one rank)."""
halo2!(h, par, A, tags) = copy_halo!(h, xhalo(par, A; tags = tags)...)
function copy_halo!(h, l, r)
    @inbounds for j in axes(h, 2), k in axes(h, 1)
        h[k, j, 1] = l[k, j]; h[k, j, 2] = r[k, j]
    end
    return h
end

"""Node of level k for the profile of a neighbour column in the Jacobian: levels at and above the cut move with it (δz =
δz of node 1) and have no ln P unknown (node 1 has δu = 0)."""
@inline chnode(k, kc) = max(k - kc + 1, 1)

"""ch: bracket a of height zz in the profile of neighbour d of column (j, i): the largest a ≤ nt − 1 with z_n[a] ≥ zz,
searched down from `kp` (the bracket of the node above); 0 above the top, nt below the bottom."""
@inline function chbracket(Z, Zh, zz, kp, j, i, d, nx, ny, nt)
    zz > nbv(Z, Zh, 1, j, i, d, nx, ny) && return 0
    zz < nbv(Z, Zh, nt, j, i, d, nx, ny) && return nt
    kk = max(kp, 1)
    while kk < nt - 1 && nbv(Z, Zh, kk + 1, j, i, d, nx, ny) >= zz
        kk += 1
    end
    return kk
end

"""
ch: the cubic Hermite interpolation in z of neighbour d of column (j, i) (d = 0: the column itself) at height zz, bracket
a (`chbracket`), for ln P (U) and two field components (P, Q). On [z_a, z_a+1], t = (zz − z_a)/h, h = z_a+1 − z_a:
f = h00 f_a + h01 f_a+1 + h (h10 m_a + h11 m_a+1) with the slopes m_k = (f_k+1 − f_k−1)/(z_k+1 − z_k−1) (one-sided at the
profile ends): C¹ in z and in every input (the bracket changes where t = 0 or 1, where f, its slope and its derivatives
agree on both sides). Returns (levels l1 … l4 = max(a − 1, 1), a, a + 1, min(a + 2, nt); the values of U, P, Q at zz;
their slopes d/dz at zz; cf, the coefficients of δU at l1 … l4; czu, czp, czq, those of δz at l1 … l4), so that δf(zz) =
Σ cf δf_l (U only; P, Q are fixed) + Σ cz δz_l + s δzz (Σ cf = 1, Σ cz = −s). Outside (a = 0 above the top, nt below the
bottom) the end value, no height derivative.
"""
@inline function herm3(Z, Zh, U, Uh, P, Ph, Q, Qh, zz, a, nt, j, i, d, nx, ny)
    @inbounds begin
        if a == 0 || a == nt
            ke = a == 0 ? 1 : nt; z0 = (0.0, 0.0, 0.0, 0.0)
            return ((ke, ke, ke, ke), (nbv(U, Uh, ke, j, i, d, nx, ny), nbv(P, Ph, ke, j, i, d, nx, ny), nbv(Q, Qh, ke, j, i, d, nx, ny)),
                    (0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), z0, z0, z0)
        end
        b = a + 1; qa = max(a - 1, 1); pb = min(b + 1, nt)
        z1 = nbv(Z, Zh, qa, j, i, d, nx, ny); z2 = nbv(Z, Zh, a, j, i, d, nx, ny)
        z3 = nbv(Z, Zh, b, j, i, d, nx, ny); z4 = nbv(Z, Zh, pb, j, i, d, nx, ny)
        h = z3 - z2; t = (zz - z2) / h; Da = z3 - z1; Db = z4 - z2
        t2 = t * t; t3 = t2 * t
        h00 = 2t3 - 3t2 + 1; h01 = -2t3 + 3t2; h10 = t3 - 2t2 + t; h11 = t3 - t2
        g01 = 6t - 6t2; g10 = 3t2 - 4t + 1; g11 = 3t2 - 2t
        function fld(F, Fh)
            f1 = nbv(F, Fh, qa, j, i, d, nx, ny); f2 = nbv(F, Fh, a, j, i, d, nx, ny)
            f3 = nbv(F, Fh, b, j, i, d, nx, ny); f4 = nbv(F, Fh, pb, j, i, d, nx, ny)
            ma = (f3 - f1) / Da; mb = (f4 - f2) / Db; X = h10 * ma + h11 * mb
            s = (f3 - f2) * g01 / h + g10 * ma + g11 * mb
            return h00 * f2 + h01 * f3 + h * X, s,
                   (h * h10 * ma / Da, s * (t - 1) - X + h * h11 * mb / Db, -s * t + X - h * h10 * ma / Da, -h * h11 * mb / Db)
        end
        vu, su, czu = fld(U, Uh); vp, sp, czp = fld(P, Ph); vq, sq_, czq = fld(Q, Qh)
        return ((qa, a, b, pb), (vu, vp, vq), (su, sp, sq_), (-h * h10 / Da, h00 - h * h11 / Db, h01 + h * h10 / Da, h * h11 / Db),
                czu, czp, czq)
    end
end

"""
ch: Cartesian horizontal derivatives at common geometrical heights (module header). For node (k; j, i) at z = z_k,j,i and
each neighbour column n (E = i + 1, W = i − 1, N = j + 1, S = j − 1; periodic, x halos across ranks) the bracket of z in
n's own height profile (all levels, decreasing) and n's ln P and field there by the cubic Hermite interpolation in z
(`herm3`); a height above n's top or below its bottom holds n's end value with zero height derivative (as the camera-ray
sampler; counted in `nout`). Then D_x f = (f_E(z) − f_W(z))/(2dx), D_y alike, ∂_z along the column (`dzcol!`), J =
(D_y B_z − ∂_z B_y, ∂_z B_x − D_x B_z, D_x B_y − D_y B_x)/μ₀, L = J × B and R_x = −D_x ln P + e^−u L_x, R_y alike, at the
nodes. Keeps for the Jacobian (`herm3` is evaluated again there from the state): the brackets (pr.chk), the state's ln P
and the x halos of z, ln P and the field (:ch_u, :chh_*), ∂_z B_x, ∂_z B_y, e^−u, and the mean slope of ln P over the four
neighbours (:ch_su, the Fourier rows).
"""
function common_height!(pr::TP, u)
    par = pr.par; d3 = size(pr.z); hs = (pr.nt, pr.ny, 2)
    U = tmap!(identity, buf(pr, :ch_u, d3...), u)
    zh = halo2!(buf(pr, :chh_z, hs...), par, pr.z, (:ch_zl, :ch_zr, :ch_zsl, :ch_zsr))
    uh = halo2!(buf(pr, :chh_u, hs...), par, U, (:ch_ul, :ch_ur, :ch_usl, :ch_usr))
    xh = halo2!(buf(pr, :chh_x, hs...), par, pr.Bx, (:ch_xl, :ch_xr, :ch_xsl, :ch_xsr))
    yh = halo2!(buf(pr, :chh_y, hs...), par, pr.By, (:ch_yl, :ch_yr, :ch_ysl, :ch_ysr))
    wh = halo2!(buf(pr, :chh_w, hs...), par, pr.Bz, (:ch_wl, :ch_wr, :ch_wsl, :ch_wsr))
    dbx = dzcol!(buf(pr, :ch_dbx, d3...), pr.Bx, pr.z); dby = dzcol!(buf(pr, :ch_dby, d3...), pr.By, pr.z)
    cnt = buf(pr, :ch_cnt, 2, pr.ny, pr.nx); ee = buf(pr, :ch_e, pr.n1, pr.ny, pr.nx); sl = buf(pr, :ch_su, pr.n1, pr.ny, pr.nx)
    common_height_cols!(pr, U, zh, uh, xh, yh, wh, dbx, dby, cnt, ee, sl)
    na = 0.0; nb = 0.0
    @inbounds for i in 1:pr.nx, j in 1:pr.ny; na += cnt[1, j, i]; nb += cnt[2, j, i]; end
    pr.nout[1] = gcount(par, round(Int, na)); pr.nout[2] = gcount(par, round(Int, nb))
    return pr
end

function common_height_cols!(pr::TP, u, zh, uh, xh, yh, wh, dbx, dby, cnt, ee, sl)
    nt, kc, n1, ny, nx = pr.nt, pr.kc, pr.n1, pr.ny, pr.nx; dx2 = 2pr.dx; dy2 = 2pr.dy
    K = pr.chk; z = pr.z; Bx, By, Bz = pr.Bx, pr.By, pr.Bz
    @cols i j nx ny begin
        @inbounds begin
            na = 0; nb = 0; a1 = 1; a2 = 1; a3 = 1; a4 = 1
            for m in 1:n1
                k = kc + m - 1; zz = z[k, j, i]
                a1 = chbracket(z, zh, zz, a1, j, i, 1, nx, ny, nt); a2 = chbracket(z, zh, zz, a2, j, i, 2, nx, ny, nt)
                a3 = chbracket(z, zh, zz, a3, j, i, 3, nx, ny, nt); a4 = chbracket(z, zh, zz, a4, j, i, 4, nx, ny, nt)
                K[1][m, j, i] = a1; K[2][m, j, i] = a2; K[3][m, j, i] = a3; K[4][m, j, i] = a4
                for a in (a1, a2, a3, a4); na += a == 0; nb += a == nt; end
                h1 = herm3(z, zh, u, uh, By, yh, Bz, wh, zz, a1, nt, j, i, 1, nx, ny)
                h2 = herm3(z, zh, u, uh, By, yh, Bz, wh, zz, a2, nt, j, i, 2, nx, ny)
                h3 = herm3(z, zh, u, uh, Bx, xh, Bz, wh, zz, a3, nt, j, i, 3, nx, ny)
                h4 = herm3(z, zh, u, uh, Bx, xh, Bz, wh, zz, a4, nt, j, i, 4, nx, ny)
                Dxu = (h1[2][1] - h2[2][1]) / dx2; DxBy = (h1[2][2] - h2[2][2]) / dx2; DxBz = (h1[2][3] - h2[2][3]) / dx2
                Dyu = (h3[2][1] - h4[2][1]) / dy2; DyBx = (h3[2][2] - h4[2][2]) / dy2; DyBz = (h3[2][3] - h4[2][3]) / dy2
                Jx = (DyBz - dby[k, j, i]) / MU0; Jy = (dbx[k, j, i] - DxBz) / MU0; Jz = (DxBy - DyBx) / MU0
                bx = Bx[k, j, i]; by = By[k, j, i]; bz = Bz[k, j, i]
                Lx = Jy * bz - Jz * by; Ly = Jz * bx - Jx * bz; Lz = Jx * by - Jy * bx
                pr.Lx[k, j, i] = Lx; pr.Ly[k, j, i] = Ly; pr.Lz[k, j, i] = Lz
                e = exp(-u[k, j, i]); ee[m, j, i] = e
                pr.Rx[m, j, i] = -Dxu + Lx * e; pr.Ry[m, j, i] = -Dyu + Ly * e
                sl[m, j, i] = (h1[3][1] + h2[3][1] + h3[3][1] + h4[3][1]) / 4
            end
            cnt[1, j, i] = na; cnt[2, j, i] = nb
        end
    end
    return pr
end

"""ch: `herm3` of node m of column (j, i) toward neighbour d at the evaluated state (`common_height!`), x steps with
(P, Q) = (B_y, B_z), y steps (B_x, B_z)."""
@inline function chh(pr::TP, z, zh, U, uh, xh, yh, wh, m, j, i, d)
    @inbounds begin
        k = node(pr, m); a = unsafe_trunc(Int, pr.chk[d][m, j, i])
        return d <= 2 ? herm3(z, zh, U, uh, pr.By, yh, pr.Bz, wh, z[k, j, i], a, pr.nt, j, i, d, pr.nx, pr.ny) :
                        herm3(z, zh, U, uh, pr.Bx, xh, pr.Bz, wh, z[k, j, i], a, pr.nt, j, i, d, pr.nx, pr.ny)
    end
end

"""ch: the state buffers of `common_height!` that the Jacobian reads (z, its halos, ln P, its halos, the field halos)."""
function chstate(pr::TP)
    hs = (pr.nt, pr.ny, 2); d3 = size(pr.z)
    return pr.z, buf(pr, :chh_z, hs...), buf(pr, :ch_u, d3...), buf(pr, :chh_u, hs...), buf(pr, :chh_x, hs...),
           buf(pr, :chh_y, hs...), buf(pr, :chh_w, hs...)
end

"""
:full: r̃_f = s_f (R̄x_f − z̄x_f q_f, R̄y_f − z̄y_f q_f, q_f), q_f = Rz_f/Δz_f, at the evaluated state (R̄, z̄ the means of
the face's two levels; z̄x = ∂z/∂x|_τ of `evaluate!`), the Cartesian components of r (module header), and the
coefficients of its Jacobian: s_f/Δz_f, q_f and z̄x_f, z̄y_f.
"""
function face_residuals!(pr::TP)
    n1, kc = pr.n1, pr.kc; mm = withM(pr); mk = pr.mk
    dz = pr.ch ? (0, 0, 0) : (n1, pr.ny, pr.nx); chd = pr.ch       # ch: R_x is Cartesian, no z̄ terms (z̄ = 0)
    zx = buf(pr, :ev_zx, dz...); zy = buf(pr, :ev_zy, dz...)     # ∂z/∂x|_τ, ∂z/∂y|_τ (levels)
    @cols i j pr.nx pr.ny begin
        @inbounds begin
            for f in 1:n1-1
                k = kc + f - 1; s = pr.sf[f, j, i]; d = pr.z[k, j, i] - pr.z[k+1, j, i]
                pr.fr[f, j, i] = s / d; pr.fq[f, j, i] = pr.Rz[f, j, i] / d
                fz = pr.fr[f, j, i] * pr.Rz[f, j, i]; pr.Fz[f, j, i] = fz
                bx = chd ? 0.0 : 0.5 * (zx[f, j, i] + zx[f+1, j, i]); by = chd ? 0.0 : 0.5 * (zy[f, j, i] + zy[f+1, j, i])
                pr.zbx[f, j, i] = bx; pr.zby[f, j, i] = by
                pr.Fx[f, j, i] = 0.5 * s * (pr.Rx[f, j, i] + pr.Rx[f+1, j, i]) - bx * fz
                pr.Fy[f, j, i] = 0.5 * s * (pr.Ry[f, j, i] + pr.Ry[f+1, j, i]) - by * fz
                if mm
                    pr.Mx[f, j, i] = 0.5 * s * (mk[10][f, j, i] + mk[10][f+1, j, i])
                    pr.My[f, j, i] = 0.5 * s * (mk[11][f, j, i] + mk[11][f+1, j, i])
                    pr.Mz[f, j, i] = 0.5 * s * (mk[12][f, j, i] + mk[12][f+1, j, i])
                end
            end
            pr.Fx[n1, j, i] = pr.Fy[n1, j, i] = pr.Fz[n1, j, i] = pr.fr[n1, j, i] = pr.fq[n1, j, i] = 0.0
            pr.zbx[n1, j, i] = pr.zby[n1, j, i] = 0.0
            mm && (pr.Mx[n1, j, i] = pr.My[n1, j, i] = pr.Mz[n1, j, i] = 0.0)
        end
    end
    return pr
end

"""
withM: freeze the field data of each face at the evaluated state (the start, with s_f): b_f = B̄/|B̄| (B̄ the mean of B at
the two levels) and β_f = 2μ₀ P̄/(B²)‾ (the means of P and |B|² of the two levels); b = ẑ and β = Inf where |B̄| ≤ 1e-30 T.
Then the face maps (`model_maps!`).
"""
function face_fields!(pr::TP, u)
    n1, kc = pr.n1, pr.kc; Bx, By, Bz = pr.Bx, pr.By, pr.Bz
    @cols i j pr.nx pr.ny begin
        @inbounds begin
            for f in 1:n1-1
                k = kc + f - 1
                bx = 0.5 * (Bx[k, j, i] + Bx[k+1, j, i]); by = 0.5 * (By[k, j, i] + By[k+1, j, i]); bz = 0.5 * (Bz[k, j, i] + Bz[k+1, j, i])
                b2 = 0.5 * (Bx[k, j, i]^2 + By[k, j, i]^2 + Bz[k, j, i]^2 + Bx[k+1, j, i]^2 + By[k+1, j, i]^2 + Bz[k+1, j, i]^2)
                nb = sqrt(bx^2 + by^2 + bz^2)
                if nb > 1e-30
                    pr.bfx[f, j, i] = bx / nb; pr.bfy[f, j, i] = by / nb; pr.bfz[f, j, i] = bz / nb
                    pr.beta[f, j, i] = MU0 * (exp(u[k, j, i]) + exp(u[k+1, j, i])) / b2
                else
                    pr.bfx[f, j, i] = pr.bfy[f, j, i] = 0.0; pr.bfz[f, j, i] = 1.0; pr.beta[f, j, i] = Inf
                end
            end
            pr.bfx[n1, j, i] = pr.bfy[n1, j, i] = 0.0; pr.bfz[n1, j, i] = 1.0; pr.beta[n1, j, i] = Inf
        end
    end
    pr.bup || return model_maps!(pr)
    beta_update!(pr, u); pr.beta0 .= pr.beta                    # :consistent: β of the geometric face mean of P
    return pr
end

"""bup: the fixed part of ln β_f, ln(2μ₀/(B²)‾_f) ((B²)‾ the mean of |B|² of the two levels); Inf where |B̄| ≤ 1e-30 T (β = Inf,
as `face_fields!`)."""
function face_lbf!(pr::TP)
    n1, kc = pr.n1, pr.kc; Bx, By, Bz = pr.Bx, pr.By, pr.Bz
    @cols i j pr.nx pr.ny begin
        @inbounds begin
            for f in 1:n1-1
                k = kc + f - 1
                bx = 0.5 * (Bx[k, j, i] + Bx[k+1, j, i]); by = 0.5 * (By[k, j, i] + By[k+1, j, i]); bz = 0.5 * (Bz[k, j, i] + Bz[k+1, j, i])
                b2 = 0.5 * (Bx[k, j, i]^2 + By[k, j, i]^2 + Bz[k, j, i]^2 + Bx[k+1, j, i]^2 + By[k+1, j, i]^2 + Bz[k+1, j, i]^2)
                pr.lbf[f, j, i] = sqrt(bx^2 + by^2 + bz^2) > 1e-30 ? log(2MU0 / b2) : Inf
            end
            pr.lbf[n1, j, i] = Inf
        end
    end
    return pr
end

"""bup: β_f at the state u, ln β_f = ln(2μ₀/(B²)‾_f) + (u_k + u_k+1)/2 (the geometric face mean of P; ∂ ln β_f/∂u = 1/2 for
each level, u on the cut level fixed), and the face maps with their β derivatives (`model_maps!`). Called by `evaluate!`."""
function beta_update!(pr::TP, u)
    n1, kc = pr.n1, pr.kc
    @cols i j pr.nx pr.ny begin
        @inbounds begin
            for f in 1:n1-1
                k = kc + f - 1
                pr.beta[f, j, i] = exp(pr.lbf[f, j, i] + 0.5 * (u[k, j, i] + u[k+1, j, i]))
            end
            pr.beta[n1, j, i] = Inf
        end
    end
    return model_maps!(pr)
end

"""
withM: the per-face maps of the model rows from β_f and the parameters (constant data of Φ). Rows of a face, with
v = r̃ + c M̃, p = b·v, v⊥ = v − p b, d = P⊥(r̃ − M̃) = P⊥G̃: :suppressed (α = 1, e = 0), the three rows v with
c = −(1 − f(β)), f = (β/β*)² for β ≤ β*, 1 above (Borrero et al. 2021, A&A 647, A190, Eq. 7: r = G + f M); :anisotropic
(c = 0), p, α v⊥ and e d with α = w = β^p/√(β^2p + β*^2p) = 1/√(1 + (β*/β)^2p) and e = ε √(1 − w²).
"""
function model_maps!(pr::TP)
    sβ, p, aβ, ε = pr.mpar; sup = pr.bal == :suppressed
    @cols i j pr.nx pr.ny begin
        @inbounds for f in 1:pr.n1
            β = pr.beta[f, j, i]
            if sup
                fb = β <= sβ ? (β / sβ)^2 : 1.0
                pr.mal[f, j, i] = 1.0; pr.mcc[f, j, i] = -(1 - fb); pr.mee[f, j, i] = 0.0
            else
                r = (aβ / β)^(2p)                                  # w² = 1/(1 + r), 1 − w² = r/(1 + r)
                pr.mal[f, j, i] = isinf(r) ? 0.0 : 1 / sqrt(1 + r); pr.mcc[f, j, i] = 0.0
                pr.mee[f, j, i] = ε > 0 ? ε * sqrt(isinf(r) ? 1.0 : r / (1 + r)) : 0.0
                if pr.bup                                          # dr/d ln β = −2p r: dw = p r w³, de = −ε p √r (1 + r)^−3/2
                    t = (1 + r)^-1.5; fin = isfinite(r)
                    pr.mad[f, j, i] = fin ? p * r * t : 0.0; pr.med[f, j, i] = fin ? -ε * p * sqrt(r) * t : 0.0
                end
            end
        end
    end
    return pr
end

"""Φ of one face per unit weight from (r̃, M̃) and its maps (`model_maps!`): |v|² (:suppressed) or p² + α²|v⊥|² + e²|d|²."""
@inline function model_sq(pr::TP, f, j, i)
    @inbounds begin
        rx = pr.Fx[f, j, i]; ry = pr.Fy[f, j, i]; rz = pr.Fz[f, j, i]; mx = pr.Mx[f, j, i]; my = pr.My[f, j, i]; mz = pr.Mz[f, j, i]
        c = pr.mcc[f, j, i]; vx = rx + c * mx; vy = ry + c * my; vz = rz + c * mz
        pr.bal == :suppressed && return vx^2 + vy^2 + vz^2
        bx = pr.bfx[f, j, i]; by = pr.bfy[f, j, i]; bz = pr.bfz[f, j, i]; α = pr.mal[f, j, i]; e = pr.mee[f, j, i]
        p = bx * vx + by * vy + bz * vz
        gx = rx - mx; gy = ry - my; gz = rz - mz; q = bx * gx + by * gy + bz * gz
        return p^2 + α^2 * ((vx - p * bx)^2 + (vy - p * by)^2 + (vz - p * bz)^2) +
               e^2 * ((gx - q * bx)^2 + (gy - q * by)^2 + (gz - q * bz)^2)
    end
end

"""
K (r, M) of one face, K = [A C]ᵀ[A C] the Gram of its model rows (b, α, c, e as in `model_maps!`): with v = r + c M,
h = (b·v) b + α² P⊥v and d = e² P⊥(r − M), returns (h + d, c h − d) as six numbers. Σ wf (δr, δM)·K (δr, δM) is the
Gauss–Newton metric of the rows, and K (r̃, M̃) their gradient.
"""
@inline function model_grad(bx, by, bz, α, c, e, rx, ry, rz, mx, my, mz)
    vx = rx + c * mx; vy = ry + c * my; vz = rz + c * mz; p = bx * vx + by * vy + bz * vz; a2 = α^2
    hx = p * bx + a2 * (vx - p * bx); hy = p * by + a2 * (vy - p * by); hz = p * bz + a2 * (vz - p * bz)
    gx = rx - mx; gy = ry - my; gz = rz - mz; q = bx * gx + by * gy + bz * gz; e2 = e^2
    dx = e2 * (gx - q * bx); dy = e2 * (gy - q * by); dz = e2 * (gz - q * bz)
    return hx + dx, hy + dy, hz + dz, c * hx - dx, c * hy - dy, c * hz - dz
end
@inline model_grad(pr::TP, f, j, i, rx, ry, rz, mx, my, mz) =
    @inbounds model_grad(pr.bfx[f, j, i], pr.bfy[f, j, i], pr.bfz[f, j, i], pr.mal[f, j, i], pr.mcc[f, j, i], pr.mee[f, j, i],
                         rx, ry, rz, mx, my, mz)

"""
bup (hybrid, c = 0): the Gram of the face's rows with ln β_f as a seventh input, (δr, δM, δb) ↦ (Aᵀy, Dᵀy), y = A (δr, δM)
+ D δb the linearised rows (b·δr, α P⊥δr + α′ δb P⊥r̃, e P⊥(δr − δM) + e′ δb P⊥G̃), D = ∂rows/∂ ln β at the evaluated
r̃, G̃ = r̃ − M̃ (α′, e′ = dα/d ln β, de/d ln β): seven numbers (r̃ part, M̃ part, ln β part). Applied to (r̃, M̃, 0) it is
the gradient of |rows|²/2 in (r̃, M̃, ln β), since rows = A (r̃, M̃).
"""
@inline function model_gradb(pr::TP, f, j, i, rx, ry, rz, mx, my, mz, db)
    @inbounds begin
        bx = pr.bfx[f, j, i]; by = pr.bfy[f, j, i]; bz = pr.bfz[f, j, i]; α = pr.mal[f, j, i]; e = pr.mee[f, j, i]
        ad = pr.mad[f, j, i]; ed = pr.med[f, j, i]
        Rx = pr.Fx[f, j, i]; Ry = pr.Fy[f, j, i]; Rz = pr.Fz[f, j, i]
        Gx = Rx - pr.Mx[f, j, i]; Gy = Ry - pr.My[f, j, i]; Gz = Rz - pr.Mz[f, j, i]
        pr0 = bx * Rx + by * Ry + bz * Rz; Px = Rx - pr0 * bx; Py = Ry - pr0 * by; Pz = Rz - pr0 * bz           # P⊥r̃
        pg0 = bx * Gx + by * Gy + bz * Gz; Qx = Gx - pg0 * bx; Qy = Gy - pg0 * by; Qz = Gz - pg0 * bz           # P⊥G̃
        s = bx * rx + by * ry + bz * rz; a = ad * db; c = ed * db
        tx = α * (rx - s * bx) + a * Px; ty = α * (ry - s * by) + a * Py; tz = α * (rz - s * bz) + a * Pz
        gx = rx - mx; gy = ry - my; gz = rz - mz; q = bx * gx + by * gy + bz * gz
        qx = e * (gx - q * bx) + c * Qx; qy = e * (gy - q * by) + c * Qy; qz = e * (gz - q * bz) + c * Qz
        return s * bx + α * tx + e * qx, s * by + α * ty + e * qy, s * bz + α * tz + e * qz, -e * qx, -e * qy, -e * qz,
               ad * (Px * tx + Py * ty + Pz * tz) + ed * (Qx * qx + Qy * qy + Qz * qz)
    end
end

"""The model rows of one face at the evaluated state (tests, diagnostics): :full r̃ (3), :suppressed v (3),
:anisotropic R_f (p, α v⊥, e d) (7; R_f the reliability, 1 unless set)."""
function model_rows(pr::TP, f, j, i)
    rx = pr.Fx[f, j, i]; ry = pr.Fy[f, j, i]; rz = pr.Fz[f, j, i]
    pr.bal == :full && return [rx, ry, rz]
    mx = pr.Mx[f, j, i]; my = pr.My[f, j, i]; mz = pr.Mz[f, j, i]; c = pr.mcc[f, j, i]
    v = [rx + c * mx, ry + c * my, rz + c * mz]
    pr.bal == :suppressed && return v
    b = [pr.bfx[f, j, i], pr.bfy[f, j, i], pr.bfz[f, j, i]]; p = b' * v; G = [rx - mx, ry - my, rz - mz]
    return pr.rel[f] .* vcat(p, pr.mal[f, j, i] .* (v .- p .* b), pr.mee[f, j, i] .* (G .- (b' * G) .* b))
end

""":full: freeze s_f = Δz_f of the evaluated state (the start) and form r̃ with it."""
function face_scales!(pr::TP)
    n1, kc = pr.n1, pr.kc
    @cols i j pr.nx pr.ny begin
        @inbounds begin
            for f in 1:n1-1; pr.sf[f, j, i] = pr.z[kc+f-1, j, i] - pr.z[kc+f, j, i]; end
            pr.sf[n1, j, i] = 1.0
        end
    end
    return face_residuals!(pr)
end

"""Horizontal (Σ wc (Rx² + Ry²)) and vertical (Σ wf Rz²) parts of Φ at the evaluated state, and the part of the vertical
one on the first `nface` faces below the cut (where a start's pressure jump at the cut shows), global. Face models:
Σ wf (F̃x² + F̃y²) and Σ wf F̃z² on the faces (of r̃; for :suppressed and :anisotropic not a split of their Φ; with the
reliability wf includes R²)."""
function phi_parts(pr::TP; nface = 3)
    h = 0.0; v = 0.0; vt = 0.0; fu = faces(pr)
    @inbounds for i in 1:pr.nx, j in 1:pr.ny
        for m in 1:pr.n1
            fu && m == pr.n1 && break
            h += fu ? pr.wf[m] * (pr.Fx[m, j, i]^2 + pr.Fy[m, j, i]^2) : pr.wc[m] * (pr.Rx[m, j, i]^2 + pr.Ry[m, j, i]^2)
        end
        for f in 1:pr.n1-1
            r = pr.wf[f] * (fu ? pr.Fz[f, j, i] : pr.Rz[f, j, i])^2
            v += r; f <= nface && (vt += r)
        end
    end
    return gsum(pr.par, h), gsum(pr.par, v), gsum(pr.par, vt)
end

"""
Residual of the evaluated state in fixed physical units, for refinement studies (the weights of Φ are not resolution
invariant: wf ∝ H²/Δz): the horizontal residuals R_x, R_y (per unit length) at the nodes and the vertical R_z/Δz (R_z is
integrated over its face) at the faces, each made dimensionless with `Href` (default 100 km, held fixed across grids)
and averaged with the volume weights (node thickness (z_m−1 − z_m+1)/2, face thickness Δz) over the first `nlayer`
levels below the cut (`cut`), the bottom `nlayer` (`bottom`), the rest (`interior`) and all (`all`): rms values,
global. Returns (horizontal = (all, cut, interior, bottom), vertical = (...)).
"""
function defect_parts(pr::TP; Href = 1e5, nlayer = 3)
    n1 = pr.n1; kc = pr.kc
    acc = zeros(2, 4, 2)                                   # (horizontal / vertical, layer, Σ w r² / Σ w)
    layer(m, n) = m <= nlayer ? 2 : m > n - nlayer ? 4 : 3
    @inbounds for i in 1:pr.nx, j in 1:pr.ny
        for m in 1:n1
            k = node(pr, m)
            w = m == 1 ? (pr.z[k, j, i] - pr.z[k+1, j, i]) / 2 : m == n1 ? (pr.z[k-1, j, i] - pr.z[k, j, i]) / 2 :
                (pr.z[k-1, j, i] - pr.z[k+1, j, i]) / 2
            r2 = Href^2 * (pr.Rx[m, j, i]^2 + pr.Ry[m, j, i]^2) / 2
            for l in (1, layer(m, n1)); acc[1, l, 1] += w * r2; acc[1, l, 2] += w; end
        end
        for f in 1:n1-1
            k = node(pr, f); d = pr.z[k, j, i] - pr.z[k+1, j, i]
            r2 = Href^2 * (pr.Rz[f, j, i] / d)^2
            for l in (1, layer(f, n1 - 1)); acc[2, l, 1] += d * r2; acc[2, l, 2] += d; end
        end
    end
    a = reshape(gsum(pr.par, vec(acc)), 2, 4, 2)
    r(c) = Tuple(sqrt(a[c, l, 1] / a[c, l, 2]) for l in 1:4)
    nt(t) = (all = t[1], cut = t[2], interior = t[3], bottom = t[4])
    return (horizontal = nt(r(1)), vertical = nt(r(2)))
end

const ROUNDOFF_K = 64.0
"""`pcg!` outcomes that are not a tolerance reached or an iteration budget spent (see `pcg!`)."""
const PCG_ABNORMAL = (:nonfinite_start, :breakdown_rz, :breakdown_pAp, :nonfinite_step, :nonfinite_update)

"""
Round-off floor of Φ at the evaluated state of `pr` (state u, heights pr.z): each residual with its terms replaced by
their magnitudes, times K·eps (K = ROUNDOFF_K; differences of neighbours estimated by the local value):

    R_x: |u|/dx + |W| |z|/dx + |L_x e|,   R_y: the same with dy,
    R_z: |u_k| + |u_k+1| + Δln τ/2 (|W a|_k + |W a|_k+1) (+ |Δz| (|t_x| s_x + |t_y| s_y)/2 in the vertical balance),

summed with the weights of Φ. A numerical-precision acceptance heuristic, not a stationarity theorem or a rigorous error
bound: Φ ≤ this floor is taken to mean the residuals are at the precision of the arithmetic that forms them. K is not
tuned; cancellation inside W and the Lorentz force is not estimated; the floor depends on the grid (1/dx) and on the
height gauge (|z| as stored: a translation of all heights moves it, as it moves the rounding of the differences of z).
It is used only for a start at the floor and a step without decrease from the floor, never to accept a stalled run.
:full: the same magnitudes on the faces, s_f (s̄x, s̄y) (means of the two levels) + |z̄| s_f/Δz_f s_z and s_f/Δz_f s_z,
with the face weights.
Global.
"""
function phi_floor(pr::TP, u)
    faces(pr) && return phi_floor_full(pr, u)
    ε = ROUNDOFF_K * eps(Float64); tx = abs(pr.tx); ty = abs(pr.ty); vt = vertical(pr)
    s = zeros(pr.ny, pr.nx)
    @cols i j pr.nx pr.ny begin
        acc = 0.0
        @inbounds begin
            for m in 1:pr.n1
                k = node(pr, m); e = exp(-u[k, j, i]); au = abs(u[k, j, i]); az = abs(pr.z[k, j, i]); aW = abs(pr.W[m, j, i])
                sx = au / pr.dx + aW * az / pr.dx + abs(pr.Lx[k, j, i] * e)
                sy = au / pr.dy + aW * az / pr.dy + abs(pr.Ly[k, j, i] * e)
                acc += pr.wc[m] * ε^2 * (sx^2 + sy^2)
            end
            for f in 1:pr.n1-1
                k = node(pr, f)
                sz = abs(u[k, j, i]) + abs(u[k+1, j, i]) +
                     pr.dl[k] / 2 * (abs(pr.W[f, j, i] * pr.a[f, j, i]) + abs(pr.W[f+1, j, i] * pr.a[f+1, j, i]))
                if vt
                    au = abs(u[k, j, i]); az = abs(pr.z[k, j, i]); aW = abs(pr.W[f, j, i])
                    sz += abs(pr.vd[f, j, i]) * (tx * (au / pr.dx + aW * az / pr.dx) + ty * (au / pr.dy + aW * az / pr.dy))
                end
                acc += pr.wf[f] * (ε * sz)^2
            end
        end
        s[j, i] = acc
    end
    return gsum(pr.par, sum(s))
end

function phi_floor_full(pr::TP, u)
    ε = ROUNDOFF_K * eps(Float64); s = zeros(pr.ny, pr.nx)
    @cols i j pr.nx pr.ny begin
        acc = 0.0
        @inbounds for f in 1:pr.n1-1
            hx = 0.0; hy = 0.0
            for m in f:f+1
                k = node(pr, m); e = exp(-u[k, j, i]); au = abs(u[k, j, i]); az = abs(pr.z[k, j, i]); aW = abs(pr.W[m, j, i])
                hx += 0.5 * (au / pr.dx + aW * az / pr.dx + abs(pr.Lx[k, j, i] * e))
                hy += 0.5 * (au / pr.dy + aW * az / pr.dy + abs(pr.Ly[k, j, i] * e))
            end
            k = node(pr, f); sf = pr.sf[f, j, i]
            sz = abs(u[k, j, i]) + abs(u[k+1, j, i]) +
                 pr.dl[k] / 2 * (abs(pr.W[f, j, i] * pr.a[f, j, i]) + abs(pr.W[f+1, j, i] * pr.a[f+1, j, i]))
            fz = pr.fr[f, j, i] * sz                         # the Cartesian terms z̄ q of the horizontal components
            acc += pr.wf[f] * ε^2 * ((sf * hx + abs(pr.zbx[f, j, i]) * fz)^2 + (sf * hy + abs(pr.zby[f, j, i]) * fz)^2 + fz^2)
        end
        s[j, i] = acc
    end
    return gsum(pr.par, sum(s))
end

function phi(pr::TP)
    faces(pr) && return phi_full(pr)
    s = zeros(pr.ny, pr.nx)
    @cols i j pr.nx pr.ny begin
        acc = 0.0
        @inbounds begin
            for m in 1:pr.n1
                acc += pr.wc[m] * (pr.Rx[m, j, i]^2 + pr.Ry[m, j, i]^2)
            end
            for f in 1:pr.n1-1
                acc += pr.wf[f] * pr.Rz[f, j, i]^2
            end
        end
        s[j, i] = acc
    end
    return gsum(pr.par, sum(s))
end

""":full: Σ_f wf |r̃_f|²; withM: Σ_f wf |rows_f|² (`model_sq`)."""
function phi_full(pr::TP)
    s = zeros(pr.ny, pr.nx); mm = withM(pr)
    @cols i j pr.nx pr.ny begin
        acc = 0.0
        @inbounds for f in 1:pr.n1-1
            acc += pr.wf[f] * (mm ? model_sq(pr, f, j, i) : pr.Fx[f, j, i]^2 + pr.Fy[f, j, i]^2 + pr.Fz[f, j, i]^2)
        end
        s[j, i] = acc
    end
    return gsum(pr.par, sum(s))
end

"""(jx, jy, jz) = J v; v slot 1 = δc (δz at the reference level), slots 2… = δ ln P. Leaves δ ln P, δz (scratch 4, 5) and
∂_xδz, ∂_yδz (6, 7; ch: the δL of the nodes in :ch_dl*, `ch_jvp!`)."""
function Jop!(pr::TP, jx, jy, jz, v)
    n1, ny, nx = pr.n1, pr.ny, pr.nx; mr = href(pr); sq = pr.sq
    du = scratch(pr, 4); dz = scratch(pr, 5); t = scratch(pr, 6); t2 = scratch(pr, 7)
    @cols i j nx ny begin
        @inbounds begin
            du[1, j, i] = 0.0
            for m in 2:n1; du[m, j, i] = v[m, j, i]; end
            # δa = −aχ δu: δz_f+1 = δz_f + h (aχ δu)_f,f+1 below the reference node, δz_f = δz_f+1 − h (aχ δu)_f,f+1 above it
            # (sq: hqa δu_f + hqb δu_f+1, `simpson4!`)
            dz[mr, j, i] = v[1, j, i]
            for f in mr:n1-1
                h = pr.dl[node(pr, f)] / 2
                dz[f+1, j, i] = dz[f, j, i] + (sq ? pr.hqa[f, j, i] * du[f, j, i] + pr.hqb[f, j, i] * du[f+1, j, i] :
                                               h * (pr.aχ[f, j, i] * du[f, j, i] + pr.aχ[f+1, j, i] * du[f+1, j, i]))
            end
            for f in mr-1:-1:1
                h = pr.dl[node(pr, f)] / 2
                dz[f, j, i] = dz[f+1, j, i] - (sq ? pr.hqa[f, j, i] * du[f, j, i] + pr.hqb[f, j, i] * du[f+1, j, i] :
                                               h * (pr.aχ[f, j, i] * du[f, j, i] + pr.aχ[f+1, j, i] * du[f+1, j, i]))
            end
            for f in 1:n1-1
                h = pr.dl[node(pr, f)] / 2
                jz[f, j, i] = du[f+1, j, i] - du[f, j, i] - (sq ? pr.rqa[f, j, i] * du[f, j, i] + pr.rqb[f, j, i] * du[f+1, j, i] :
                                                             h * (pr.dw[f, j, i] * du[f, j, i] + pr.dw[f+1, j, i] * du[f+1, j, i]))
            end
            jz[n1, j, i] = 0.0
        end
    end
    pr.ch && return ch_jvp!(pr, jx, jy, jz, du, dz)
    sddx!(jx, du, pr.dx, pr.par); sddx!(t, dz, pr.dx, pr.par)
    tmap!((a, W, b, l, d) -> -a - W * b + l * d, jx, jx, pr.W, t, pr.lx, du)
    sddy!(jy, du, pr.dy); sddy!(t2, dz, pr.dy)
    tmap!((a, W, b, l, d) -> -a - W * b + l * d, jy, jy, pr.W, t2, pr.ly, du)
    # Lorentz force through the heights: t = ∂_xδz, t2 = ∂_yδz, ζ from the vertical neighbours
    @cols i j nx ny begin
        @inbounds begin
            Tp = 0.0
            for m in 1:n1
                zm = m == 1 ? dz[1, j, i] : dz[m-1, j, i]          # δz above the cut = δz at the cut
                ζ = m < n1 ? (zm - dz[m+1, j, i]) / pr.zden[m, j, i] : (dz[n1-1, j, i] - dz[n1, j, i]) / pr.zden[m, j, i]
                X = t[m, j, i]; Y = t2[m, j, i]
                jx[m, j, i] += pr.px[m, j, i] * ζ + pr.pXx[m, j, i] * X + pr.pYx[m, j, i] * Y
                jy[m, j, i] += pr.py[m, j, i] * ζ + pr.pXy[m, j, i] * X + pr.pYy[m, j, i] * Y
                T = pr.zζ[m, j, i] * ζ + pr.zX[m, j, i] * X + pr.zY[m, j, i] * Y
                m >= 2 && (jz[m-1, j, i] += sq ? pr.lqa[m-1, j, i] * Tp + pr.lqb[m-1, j, i] * T : pr.dl[node(pr, m - 1)] / 2 * (Tp + T))
                Tp = T
            end
        end
    end
    if vertical(pr)                                    # δR_v = δR_ray − δΔz t·R̄_h − Δz t·δR̄_h
        tx = pr.tx; ty = pr.ty
        @cols i j nx ny begin
            @inbounds for f in 1:n1-1
                jz[f, j, i] -= (dz[f, j, i] - dz[f+1, j, i]) * pr.vq[f, j, i] +
                               pr.vd[f, j, i] * 0.5 * (tx * (jx[f, j, i] + jx[f+1, j, i]) + ty * (jy[f, j, i] + jy[f+1, j, i]))
            end
        end
    end
end

"""
ch part of `Jop!` from δ ln P and δz of the nodes (`du`, `dz`): per node and neighbour d the interpolated perturbation
δf_d(z) = Σ cf δu_n[l] + Σ cz δz_n[l] + s δz (`herm3` at the evaluated state; levels at and above the cut: `chnode`; the
field is fixed: no cf), δD_x f = (δf_E − δf_W)/(2dx), δ(∂_z B) = −∂_z B ζ, δJ, δL = δJ × B, δR_x = −δD_x ln P − e L_x δu +
e δL_x (R_y alike), into jx, jy; the Lorentz part of the vertical rows, T = e δL_z (× a for the trapezoid), into jz as
`Jop!`; δL into :ch_dlx, :ch_dly, :ch_dlz (`Jm!`).
"""
function ch_jvp!(pr::TP, jx, jy, jz, du, dz)
    par = pr.par; d = size(du); hs = (pr.n1, pr.ny, 2)
    duh = halo2!(buf(pr, :chj_uh, hs...), par, du, (:chj_ul, :chj_ur, :chj_usl, :chj_usr))
    dzh = halo2!(buf(pr, :chj_zh, hs...), par, dz, (:chj_zl, :chj_zr, :chj_zsl, :chj_zsr))
    return ch_jvp_cols!(pr, jx, jy, jz, du, dz, duh, dzh, buf(pr, :ch_dlx, d...), buf(pr, :ch_dly, d...), buf(pr, :ch_dlz, d...),
                        chstate(pr)...)
end

"""ch: δf toward neighbour d of `herm3` coefficients `hc` (levels → nodes), δ ln P `du` and δz `dz` with their halos:
(δ ln P part, δB₁ part, δB₂ part) without the node's own δz, and the three slopes."""
@inline function chdelta(hc, du, duh, dz, dzh, kc, j, i, d, nx, ny)
    @inbounds begin
        l = hc[1]; cf = hc[4]; cu = hc[5]; cp = hc[6]; cq = hc[7]
        fu = 0.0; fp = 0.0; fq = 0.0
        for s in 1:4
            n = chnode(l[s], kc); δz = nbv(dz, dzh, n, j, i, d, nx, ny)
            fu += cf[s] * nbv(du, duh, n, j, i, d, nx, ny) + cu[s] * δz; fp += cp[s] * δz; fq += cq[s] * δz
        end
        return fu, fp, fq
    end
end

function ch_jvp_cols!(pr::TP, jx, jy, jz, du, dz, duh, dzh, dLx, dLy, dLz, z, zh, U, uh, xh, yh, wh)
    nt, kc, n1, ny, nx = pr.nt, pr.kc, pr.n1, pr.ny, pr.nx; dx2 = 2pr.dx; dy2 = 2pr.dy; sq = pr.sq
    ee = buf(pr, :ch_e, n1, ny, nx); dbx = buf(pr, :ch_dbx, size(pr.z)...); dby = buf(pr, :ch_dby, size(pr.z)...)
    @cols i j nx ny begin
        @inbounds begin
            Tp = 0.0
            for m in 1:n1
                k = node(pr, m); zP = dz[m, j, i]
                zm = m == 1 ? dz[1, j, i] : dz[m-1, j, i]
                ζ = m < n1 ? (zm - dz[m+1, j, i]) / pr.zden[m, j, i] : (dz[n1-1, j, i] - dz[n1, j, i]) / pr.zden[m, j, i]
                h1 = chh(pr, z, zh, U, uh, xh, yh, wh, m, j, i, 1); h2 = chh(pr, z, zh, U, uh, xh, yh, wh, m, j, i, 2)
                h3 = chh(pr, z, zh, U, uh, xh, yh, wh, m, j, i, 3); h4 = chh(pr, z, zh, U, uh, xh, yh, wh, m, j, i, 4)
                u1, p1, q1 = chdelta(h1, du, duh, dz, dzh, kc, j, i, 1, nx, ny); u2, p2, q2 = chdelta(h2, du, duh, dz, dzh, kc, j, i, 2, nx, ny)
                u3, p3, q3 = chdelta(h3, du, duh, dz, dzh, kc, j, i, 3, nx, ny); u4, p4, q4 = chdelta(h4, du, duh, dz, dzh, kc, j, i, 4, nx, ny)
                s1 = h1[3]; s2 = h2[3]; s3 = h3[3]; s4 = h4[3]
                dDxu = (u1 + s1[1] * zP - u2 - s2[1] * zP) / dx2
                dDxBy = (p1 + s1[2] * zP - p2 - s2[2] * zP) / dx2; dDxBz = (q1 + s1[3] * zP - q2 - s2[3] * zP) / dx2
                dDyu = (u3 + s3[1] * zP - u4 - s4[1] * zP) / dy2
                dDyBx = (p3 + s3[2] * zP - p4 - s4[2] * zP) / dy2; dDyBz = (q3 + s3[3] * zP - q4 - s4[3] * zP) / dy2
                dJx = (dDyBz + dby[k, j, i] * ζ) / MU0; dJy = (-dbx[k, j, i] * ζ - dDxBz) / MU0; dJz = (dDxBy - dDyBx) / MU0
                bx = pr.Bx[k, j, i]; by = pr.By[k, j, i]; bz = pr.Bz[k, j, i]
                lx = dJy * bz - dJz * by; ly = dJz * bx - dJx * bz; lz = dJx * by - dJy * bx
                e = ee[m, j, i]; δu = du[m, j, i]
                jx[m, j, i] = -dDxu - e * pr.Lx[k, j, i] * δu + e * lx
                jy[m, j, i] = -dDyu - e * pr.Ly[k, j, i] * δu + e * ly
                dLx[m, j, i] = lx; dLy[m, j, i] = ly; dLz[m, j, i] = lz
                Tc = sq ? e * lz : e * pr.a[m, j, i] * lz
                m >= 2 && (jz[m-1, j, i] += sq ? pr.lqa[m-1, j, i] * Tp + pr.lqb[m-1, j, i] * Tc : pr.dl[node(pr, m - 1)] / 2 * (Tp + Tc))
                Tp = Tc
            end
        end
    end
    return nothing
end

"""Horizontal weights of JᵀR with the R̄_h part of the vertical-balance residual added (inclined, D0)."""
function vertical_weights(pr::TP, rx0, ry0, rz)
    rx = tmap!(identity, scratch(pr, 14), rx0); ry = tmap!(identity, scratch(pr, 15), ry0)
    @cols i j pr.nx pr.ny begin
        @inbounds for f in 1:pr.n1-1
            h = -0.5 * pr.vd[f, j, i] * rz[f, j, i]
            rx[f, j, i] += h * pr.tx; rx[f+1, j, i] += h * pr.tx
            ry[f, j, i] += h * pr.ty; ry[f+1, j, i] += h * pr.ty
        end
    end
    return rx, ry
end

"""out = Jᵀ (rx, ry, rz); `zq` (per face, or nothing): adds the cotangent of the term −zq_f rz_f δΔz_f (:full); `cX`, `cY`
(per level, or nothing): cotangents of ∂_xδz, ∂_yδz added (:full); `cζ`, `cu` (per level, or nothing): those of ζ and
of δ ln P on the level (withM: M = eL). ch: `hx`, `hy`, `hz` (per level, or nothing) the cotangents of e^−u L (withM)
in place of cζ, cX, cY (`ch_jt!`)."""
function JTop!(pr::TP, out, rx0, ry0, rz, zq = nothing, cX = nothing, cY = nothing, cζ = nothing, cu = nothing,
               hx = nothing, hy = nothing, hz = nothing)
    n1, ny, nx = pr.n1, pr.ny, pr.nx; par = pr.par; mr = href(pr); sq = pr.sq
    rx, ry = vertical(pr) ? vertical_weights(pr, rx0, ry0, rz) : (rx0, ry0)   # one assignment: no boxed captures
    a = scratch(pr, 8); b = scratch(pr, 9); t = scratch(pr, 10); gX = scratch(pr, 11); gY = scratch(pr, 12); gζ = scratch(pr, 13)
    pr.ch ? ch_jt!(pr, out, t, gζ, rx, ry, rz, cu, hx, hy, hz) : JTlevels!(pr, out, a, b, t, gX, gY, gζ, rx, ry, rz, cX, cY, cζ, cu)
    JTcolumns!(pr, out, t, gζ, rz, zq)
    return out
end

"""The τ-surface part of `JTop!`: level cotangents of R_x, R_y (and the Lorentz terms of the vertical rows) onto δ ln P
(`out`), δz (`t`) and ζ (`gζ`, divided by its denominator)."""
function JTlevels!(pr::TP, out, a, b, t, gX, gY, gζ, rx, ry, rz, cX, cY, cζ, cu)
    n1, ny, nx = pr.n1, pr.ny, pr.nx; par = pr.par; sq = pr.sq
    sddx!(out, rx, pr.dx, par); sddy!(a, ry, pr.dy)            # (−D)ᵀ = D
    tmap!((o, a, lx, x, ly, y) -> o + (a + lx * x + ly * y), out, out, a, pr.lx, rx, pr.ly, ry)
    tmap!(*, a, pr.W, rx); tmap!(*, b, pr.W, ry)
    sddx!(t, a, pr.dx, par); sddy!(a, b, pr.dy); tmap!(+, t, t, a)   # gradient with respect to δz on the nodes
    @cols i j nx ny begin
        @inbounds for m in 1:n1
            sm = sq ? (m >= 2 ? pr.lqb[m-1, j, i] * rz[m-1, j, i] : 0.0) + (m < n1 ? pr.lqa[m, j, i] * rz[m, j, i] : 0.0) :
                 (m >= 2 ? pr.dl[node(pr, m - 1)] / 2 * rz[m-1, j, i] : 0.0) + (m < n1 ? pr.dl[node(pr, m)] / 2 * rz[m, j, i] : 0.0)
            X = rx[m, j, i]; Y = ry[m, j, i]
            gζ[m, j, i] = (pr.px[m, j, i] * X + pr.py[m, j, i] * Y + pr.zζ[m, j, i] * sm + (cζ === nothing ? 0.0 : cζ[m, j, i])) /
                          pr.zden[m, j, i]
            gX[m, j, i] = pr.pXx[m, j, i] * X + pr.pXy[m, j, i] * Y + pr.zX[m, j, i] * sm
            gY[m, j, i] = pr.pYx[m, j, i] * X + pr.pYy[m, j, i] * Y + pr.zY[m, j, i] * sm
            cX === nothing || (gX[m, j, i] += cX[m, j, i]; gY[m, j, i] += cY[m, j, i])
            cu === nothing || (out[m, j, i] += cu[m, j, i])                # (slot 1 is overwritten with δc below)
        end
    end
    sddx!(a, gX, pr.dx, par); tmap!(-, t, t, a); sddy!(a, gY, pr.dy); tmap!(-, t, t, a)     # Dᵀ = −D
    return nothing
end

"""The column part of `JTop!`: ζ's cotangent `gζ` onto δz, the δΔz terms (inclined; `zq`), the vertical rows (sq: rqa,
rqb) and the height operator (sq: hqa, hqb), the cotangents `t` of δz onto δ ln P and δc (slot 1)."""
function JTcolumns!(pr::TP, out, t, gζ, rz, zq)
    n1, ny, nx = pr.n1, pr.ny, pr.nx; mr = href(pr); sq = pr.sq
    @cols i j nx ny begin
        @inbounds begin
            for m in 1:n1-1
                gg = gζ[m, j, i]
                t[m == 1 ? 1 : m - 1, j, i] += gg; t[m+1, j, i] -= gg
            end
            gg = gζ[n1, j, i]; t[n1-1, j, i] += gg; t[n1, j, i] -= gg
            if vertical(pr)                                # the δΔz part of R_v
                for f in 1:n1-1
                    h = pr.vq[f, j, i] * rz[f, j, i]
                    t[f, j, i] -= h; t[f+1, j, i] += h
                end
            end
            if zq !== nothing                              # :full, the δ(1/Δz_f) part of r̃_z
                for f in 1:n1-1
                    h = zq[f, j, i] * rz[f, j, i]
                    t[f, j, i] -= h; t[f+1, j, i] += h
                end
            end
        end
    end
    @cols i j nx ny begin
        @inbounds begin
            G = 0.0; tc = t[1, j, i]
            for f in n1-1:-1:1
                h = pr.dl[node(pr, f)] / 2
                r = rz[f, j, i]
                out[f+1, j, i] += r * (1 - (sq ? pr.rqb[f, j, i] : h * pr.dw[f+1, j, i]))
                out[f, j, i] += r * (-1 - (sq ? pr.rqa[f, j, i] : h * pr.dw[f, j, i]))
                tc += t[f+1, j, i]
                if f >= mr                                     # faces below the reference node move the nodes under them
                    G += t[f+1, j, i]
                    out[f, j, i] += (sq ? pr.hqa[f, j, i] : h * pr.aχ[f, j, i]) * G
                    out[f+1, j, i] += (sq ? pr.hqb[f, j, i] : h * pr.aχ[f+1, j, i]) * G
                end
            end
            G = 0.0
            for f in 1:mr-1                                    # faces above it, with the opposite sign, the nodes over them
                h = pr.dl[node(pr, f)] / 2
                G += t[f, j, i]
                out[f, j, i] -= (sq ? pr.hqa[f, j, i] : h * pr.aχ[f, j, i]) * G
                out[f+1, j, i] -= (sq ? pr.hqb[f, j, i] : h * pr.aχ[f+1, j, i]) * G
            end
            out[1, j, i] = tc                                  # slot 1 is δc (ln P at k_c is fixed)
        end
    end
    return out
end

"""
ch part of `JTop!`, the transpose of `ch_jvp!`: per node, the cotangents of R_x, R_y (rx, ry), of the Lorentz part of the
vertical rows (from rz) and withM of e^−u L (hx, hy, hz) give that of δL (gL), of δJ (B × gL/μ₀), of the derivatives
δD f and ζ; δD_x f = (δf_E − δf_W)/(2dx) with δf_d = Σ cf δu_n + Σ cz δz_n + s δz (`herm3`) sends Σ_d ±c s_d/(2Δ) to the
node's δz and the rest to the levels of the neighbours. Pass 1 writes the node's own terms (out: δ ln P, t: δz, gζ) and per
node the cotangents of the three x derivatives (cX: δD_x ln P, δD_x B_y, δD_x B_z, over 2dx) and y ones (cY: δD_y ln P,
δD_y B_x, δD_y B_z, over 2dy); pass 2 gathers, per column, those of the nodes of its four neighbours whose brackets lie in
it (`herm3` on the column's own profile at the neighbour node's height; x halos across ranks), in a fixed order: the same
sums on any thread count or decomposition.
"""
function ch_jt!(pr::TP, out, t, gζ, rx, ry, rz, cu, hx, hy, hz)
    par = pr.par; d = size(out); hs = (pr.n1, pr.ny, 2)
    cX = (buf(pr, :chq_x1, d...), buf(pr, :chq_x2, d...), buf(pr, :chq_x3, d...))
    cY = (buf(pr, :chq_y1, d...), buf(pr, :chq_y2, d...), buf(pr, :chq_y3, d...))
    st = chstate(pr)
    ch_jt_nodes!(pr, out, t, gζ, rx, ry, rz, cu, hx, hy, hz, cX, cY, st...)
    xh = (halo2!(buf(pr, :chq_h1, hs...), par, cX[1], (:chq_1l, :chq_1r, :chq_1sl, :chq_1sr)),
          halo2!(buf(pr, :chq_h2, hs...), par, cX[2], (:chq_2l, :chq_2r, :chq_2sl, :chq_2sr)),
          halo2!(buf(pr, :chq_h3, hs...), par, cX[3], (:chq_3l, :chq_3r, :chq_3sl, :chq_3sr)))
    kh = (halo2!(buf(pr, :chq_ke, hs...), par, pr.chk[1], (:chq_kel, :chq_ker, :chq_kesl, :chq_kesr)),
          halo2!(buf(pr, :chq_kw, hs...), par, pr.chk[2], (:chq_kwl, :chq_kwr, :chq_kwsl, :chq_kwsr)))
    return ch_jt_gather!(pr, out, t, cX, cY, xh, kh, st...)
end

function ch_jt_nodes!(pr::TP, out, t, gζ, rx, ry, rz, cu, hx, hy, hz, cX, cY, z, zh, U, uh, xh, yh, wh)
    n1, ny, nx = pr.n1, pr.ny, pr.nx; dx2 = 2pr.dx; dy2 = 2pr.dy; sq = pr.sq; mk = pr.mk
    ee = buf(pr, :ch_e, n1, ny, nx); dbx = buf(pr, :ch_dbx, size(pr.z)...); dby = buf(pr, :ch_dby, size(pr.z)...)
    @cols i j nx ny begin
        @inbounds for m in 1:n1
            k = node(pr, m); e = ee[m, j, i]
            sm = sq ? (m >= 2 ? pr.lqb[m-1, j, i] * rz[m-1, j, i] : 0.0) + (m < n1 ? pr.lqa[m, j, i] * rz[m, j, i] : 0.0) :
                 pr.a[m, j, i] * ((m >= 2 ? pr.dl[node(pr, m - 1)] / 2 * rz[m-1, j, i] : 0.0) + (m < n1 ? pr.dl[node(pr, m)] / 2 * rz[m, j, i] : 0.0))
            X = rx[m, j, i]; Y = ry[m, j, i]
            gx = e * X; gy = e * Y; gz = e * sm
            o = pr.lx[m, j, i] * X + pr.ly[m, j, i] * Y
            if hx !== nothing                                  # δ(eL) = e δL − eL δu
                gx += e * hx[m, j, i]; gy += e * hy[m, j, i]; gz += e * hz[m, j, i]
                o -= mk[10][m, j, i] * hx[m, j, i] + mk[11][m, j, i] * hy[m, j, i] + mk[12][m, j, i] * hz[m, j, i]
            end
            cu === nothing || (o += cu[m, j, i])
            out[m, j, i] = o
            bx = pr.Bx[k, j, i]; by = pr.By[k, j, i]; bz = pr.Bz[k, j, i]
            Jx = (by * gz - bz * gy) / MU0; Jy = (bz * gx - bx * gz) / MU0; Jz = (bx * gy - by * gx) / MU0
            gζ[m, j, i] = (Jx * dby[k, j, i] - Jy * dbx[k, j, i]) / pr.zden[m, j, i]
            xu = -X / dx2; xp = Jz / dx2; xq = -Jy / dx2               # of δD_x ln P, δD_x B_y, δD_x B_z (/2dx)
            yu = -Y / dy2; yp = -Jz / dy2; yq = Jx / dy2               # of δD_y ln P, δD_y B_x, δD_y B_z (/2dy)
            cX[1][m, j, i] = xu; cX[2][m, j, i] = xp; cX[3][m, j, i] = xq
            cY[1][m, j, i] = yu; cY[2][m, j, i] = yp; cY[3][m, j, i] = yq
            s1 = chh(pr, z, zh, U, uh, xh, yh, wh, m, j, i, 1)[3]; s2 = chh(pr, z, zh, U, uh, xh, yh, wh, m, j, i, 2)[3]
            s3 = chh(pr, z, zh, U, uh, xh, yh, wh, m, j, i, 3)[3]; s4 = chh(pr, z, zh, U, uh, xh, yh, wh, m, j, i, 4)[3]
            t[m, j, i] = xu * (s1[1] - s2[1]) + xp * (s1[2] - s2[2]) + xq * (s1[3] - s2[3]) +
                         yu * (s3[1] - s4[1]) + yp * (s3[2] - s4[2]) + yq * (s3[3] - s4[3])
        end
    end
    return nothing
end

function ch_jt_gather!(pr::TP, out, t, cX, cY, xh3, kh, z, zh, U, uh, xh, yh, wh)
    n1, ny, nx, kc, nt = pr.n1, pr.ny, pr.nx, pr.kc, pr.nt; K = pr.chk
    @cols i j nx ny begin
        @inbounds begin
            jn = j == ny ? 1 : j + 1; js = j == 1 ? ny : j - 1
            for src in 1:4                                     # the neighbour whose bracket toward (j, i) is taken
                for m in 1:n1
                    k = kc + m - 1
                    if src == 1                                # W neighbour (i − 1): its E bracket, +cX
                        il = i == 1
                        zz = il ? zh[k, j, 1] : z[k, j, i-1]; a = unsafe_trunc(Int, il ? kh[1][m, j, 1] : K[1][m, j, i-1])
                        cu = il ? xh3[1][m, j, 1] : cX[1][m, j, i-1]; cp = il ? xh3[2][m, j, 1] : cX[2][m, j, i-1]
                        cq = il ? xh3[3][m, j, 1] : cX[3][m, j, i-1]
                    elseif src == 2                            # E neighbour (i + 1): its W bracket, −cX
                        ir = i == nx
                        zz = ir ? zh[k, j, 2] : z[k, j, i+1]; a = unsafe_trunc(Int, ir ? kh[2][m, j, 2] : K[2][m, j, i+1])
                        cu = -(ir ? xh3[1][m, j, 2] : cX[1][m, j, i+1]); cp = -(ir ? xh3[2][m, j, 2] : cX[2][m, j, i+1])
                        cq = -(ir ? xh3[3][m, j, 2] : cX[3][m, j, i+1])
                    elseif src == 3                            # S neighbour (j − 1): its N bracket, +cY
                        zz = z[k, js, i]; a = unsafe_trunc(Int, K[3][m, js, i]); cu = cY[1][m, js, i]; cp = cY[2][m, js, i]; cq = cY[3][m, js, i]
                    else                                       # N neighbour (j + 1): its S bracket, −cY
                        zz = z[k, jn, i]; a = unsafe_trunc(Int, K[4][m, jn, i]); cu = -cY[1][m, jn, i]; cp = -cY[2][m, jn, i]; cq = -cY[3][m, jn, i]
                    end
                    hc = src <= 2 ? herm3(z, zh, U, uh, pr.By, yh, pr.Bz, wh, zz, a, nt, j, i, 0, nx, ny) :
                                    herm3(z, zh, U, uh, pr.Bx, xh, pr.Bz, wh, zz, a, nt, j, i, 0, nx, ny)
                    l = hc[1]; cf = hc[4]; czu = hc[5]; czp = hc[6]; czq = hc[7]
                    for s in 1:4
                        n = chnode(l[s], kc)
                        out[n, j, i] += cf[s] * cu; t[n, j, i] += czu[s] * cu + czp[s] * cp + czq[s] * cq
                    end
                end
            end
        end
    end
    return nothing
end

"""
:full: (fx, fy, fz) = J v of r̃ per face (row n1 zero): δr̃_z = (s_f/Δz_f) (δRz_f − q_f δΔz_f) with δΔz_f from the legacy
JVP's δz (scratch 5), δr̃_x = s_f (δRx_k + δRx_k+1)/2 − r̃_z δz̄x_f − z̄x_f δr̃_z with δz̄x_f the mean of its ∂_xδz
(scratch 6; y: scratch 7).
"""
function Jfull!(pr::TP, fx, fy, fz, v)
    Jop!(pr, fx, fy, fz, v)
    n1 = pr.n1; dz = scratch(pr, 5); X = scratch(pr, 6); Y = scratch(pr, 7); chd = pr.ch
    @cols i j pr.nx pr.ny begin
        @inbounds begin
            for f in 1:n1-1                                    # in place: row f+1 is read before it is overwritten
                s = 0.5 * pr.sf[f, j, i]; Fz = pr.Fz[f, j, i]
                dfz = pr.fr[f, j, i] * (fz[f, j, i] - pr.fq[f, j, i] * (dz[f, j, i] - dz[f+1, j, i])); fz[f, j, i] = dfz
                if chd                                         # ch: R_x is Cartesian (no z̄ terms)
                    fx[f, j, i] = s * (fx[f, j, i] + fx[f+1, j, i]); fy[f, j, i] = s * (fy[f, j, i] + fy[f+1, j, i])
                    continue
                end
                fx[f, j, i] = s * (fx[f, j, i] + fx[f+1, j, i]) - 0.5 * Fz * (X[f, j, i] + X[f+1, j, i]) - pr.zbx[f, j, i] * dfz
                fy[f, j, i] = s * (fy[f, j, i] + fy[f+1, j, i]) - 0.5 * Fz * (Y[f, j, i] + Y[f+1, j, i]) - pr.zby[f, j, i] * dfz
            end
            fx[n1, j, i] = fy[n1, j, i] = fz[n1, j, i] = 0.0
        end
    end
    return fx, fy, fz
end

"""
:full: out = Jᵀ (gx, gy, gz) of r̃ per face (row n1 ignored), through the legacy JᵀJ with level cotangents (and those
of ∂_xδz, ∂_yδz from the z̄ terms). withM: (hx, hy, hz), the cotangents of M̃ per face, added: onto the levels as
s_f/2 each, then through δ(eL)_c = (eL_ζ)_c ζ + (eL_X)_c ∂_xδz + (eL_Y)_c ∂_yδz − (eL)_c δ ln P. bup: `hb`, those of
ln β_f, onto δ ln P of the face's two levels as 1/2 each.
"""
function JTfull!(pr::TP, out, gx, gy, gz, hx = nothing, hy = nothing, hz = nothing, hb = nothing)
    n1, ny, nx = pr.n1, pr.ny, pr.nx; mk = pr.mk
    rx = buf(pr, :jtf_rx, n1, ny, nx); ry = buf(pr, :jtf_ry, n1, ny, nx); rz = buf(pr, :jtf_rz, n1, ny, nx)
    cX = buf(pr, :jtf_cx, n1, ny, nx); cY = buf(pr, :jtf_cy, n1, ny, nx)
    cζ = hx === nothing ? cX : buf(pr, :jtf_cz, n1, ny, nx); cu = hx === nothing ? cX : buf(pr, :jtf_cu, n1, ny, nx)   # (concrete types)
    pr.ch && return JTfull_ch!(pr, out, gx, gy, gz, hx, hy, hz, hb, rx, ry, rz, cu)
    @cols i j nx ny begin
        @inbounds begin
            for m in 1:n1
                a = m < n1 ? 0.5 * pr.sf[m, j, i] : 0.0; b = m > 1 ? 0.5 * pr.sf[m-1, j, i] : 0.0
                rx[m, j, i] = (m < n1 ? a * gx[m, j, i] : 0.0) + (m > 1 ? b * gx[m-1, j, i] : 0.0)
                ry[m, j, i] = (m < n1 ? a * gy[m, j, i] : 0.0) + (m > 1 ? b * gy[m-1, j, i] : 0.0)
                rz[m, j, i] = m < n1 ? pr.fr[m, j, i] * (gz[m, j, i] - pr.zbx[m, j, i] * gx[m, j, i] - pr.zby[m, j, i] * gy[m, j, i]) : 0.0
                cX[m, j, i] = -0.5 * ((m < n1 ? pr.Fz[m, j, i] * gx[m, j, i] : 0.0) + (m > 1 ? pr.Fz[m-1, j, i] * gx[m-1, j, i] : 0.0))
                cY[m, j, i] = -0.5 * ((m < n1 ? pr.Fz[m, j, i] * gy[m, j, i] : 0.0) + (m > 1 ? pr.Fz[m-1, j, i] * gy[m-1, j, i] : 0.0))
                if hx !== nothing
                    a = m < n1 ? 0.5 * pr.sf[m, j, i] : 0.0; b = m > 1 ? 0.5 * pr.sf[m-1, j, i] : 0.0
                    lx = (m < n1 ? a * hx[m, j, i] : 0.0) + (m > 1 ? b * hx[m-1, j, i] : 0.0)
                    ly = (m < n1 ? a * hy[m, j, i] : 0.0) + (m > 1 ? b * hy[m-1, j, i] : 0.0)
                    lz = (m < n1 ? a * hz[m, j, i] : 0.0) + (m > 1 ? b * hz[m-1, j, i] : 0.0)
                    cζ[m, j, i] = mk[1][m, j, i] * lx + mk[2][m, j, i] * ly + mk[3][m, j, i] * lz
                    cX[m, j, i] += mk[4][m, j, i] * lx + mk[5][m, j, i] * ly + mk[6][m, j, i] * lz
                    cY[m, j, i] += mk[7][m, j, i] * lx + mk[8][m, j, i] * ly + mk[9][m, j, i] * lz
                    cu[m, j, i] = -(mk[10][m, j, i] * lx + mk[11][m, j, i] * ly + mk[12][m, j, i] * lz)
                    hb === nothing || (cu[m, j, i] += 0.5 * ((m < n1 ? hb[m, j, i] : 0.0) + (m > 1 ? hb[m-1, j, i] : 0.0)))
                end
            end
        end
    end
    return hx === nothing ? JTop!(pr, out, rx, ry, rz, pr.fq, cX, cY) : JTop!(pr, out, rx, ry, rz, pr.fq, cX, cY, cζ, cu)
end

"""ch: `JTfull!` with Cartesian R_x (no z̄ terms): level cotangents of R_x, R_y, the face ones of Rz, withM those of e^−u L
onto the levels (s_f/2 each) and of δ ln P (−e L·, bup the ln β ones), then `JTop!` (`ch_jt!`)."""
function JTfull_ch!(pr::TP, out, gx, gy, gz, hx, hy, hz, hb, rx, ry, rz, cu)
    n1, ny, nx = pr.n1, pr.ny, pr.nx; mk = pr.mk; d = hx === nothing ? (0, 0, 0) : (n1, ny, nx)
    lx = buf(pr, :jtf_lx, d...); ly = buf(pr, :jtf_ly, d...); lz = buf(pr, :jtf_lz, d...)
    @cols i j nx ny begin
        @inbounds for m in 1:n1
            a = m < n1 ? 0.5 * pr.sf[m, j, i] : 0.0; b = m > 1 ? 0.5 * pr.sf[m-1, j, i] : 0.0
            rx[m, j, i] = (m < n1 ? a * gx[m, j, i] : 0.0) + (m > 1 ? b * gx[m-1, j, i] : 0.0)
            ry[m, j, i] = (m < n1 ? a * gy[m, j, i] : 0.0) + (m > 1 ? b * gy[m-1, j, i] : 0.0)
            rz[m, j, i] = m < n1 ? pr.fr[m, j, i] * gz[m, j, i] : 0.0
            if hx !== nothing
                lx[m, j, i] = (m < n1 ? a * hx[m, j, i] : 0.0) + (m > 1 ? b * hx[m-1, j, i] : 0.0)
                ly[m, j, i] = (m < n1 ? a * hy[m, j, i] : 0.0) + (m > 1 ? b * hy[m-1, j, i] : 0.0)
                lz[m, j, i] = (m < n1 ? a * hz[m, j, i] : 0.0) + (m > 1 ? b * hz[m-1, j, i] : 0.0)
                cu[m, j, i] = hb === nothing ? 0.0 : 0.5 * ((m < n1 ? hb[m, j, i] : 0.0) + (m > 1 ? hb[m-1, j, i] : 0.0))
            end
        end
    end
    return hx === nothing ? JTop!(pr, out, rx, ry, rz, pr.fq) : JTop!(pr, out, rx, ry, rz, pr.fq, nothing, nothing, nothing, cu, lx, ly, lz)
end

"""
withM: (mx, my, mz) = J v of M̃ per face (row n1 zero), after `Jfull!` (its Jop! leaves δ ln P, δz, ∂_xδz, ∂_yδz in
scratch 4–7): δM̃_f = s_f (δ(eL)_k + δ(eL)_k+1)/2, δ(eL) as in `JTfull!`, ζ from δz as in Jop!.
"""
function Jm!(pr::TP, mx, my, mz)
    pr.ch && return Jm_ch!(pr, mx, my, mz)
    n1 = pr.n1; du = scratch(pr, 4); dz = scratch(pr, 5); X = scratch(pr, 6); Y = scratch(pr, 7); mk = pr.mk
    @cols i j pr.nx pr.ny begin
        @inbounds begin
            ax = 0.0; ay = 0.0; az = 0.0
            for m in 1:n1
                zm = m == 1 ? dz[1, j, i] : dz[m-1, j, i]
                ζ = m < n1 ? (zm - dz[m+1, j, i]) / pr.zden[m, j, i] : (dz[n1-1, j, i] - dz[n1, j, i]) / pr.zden[m, j, i]
                x = X[m, j, i]; y = Y[m, j, i]; d = du[m, j, i]
                lx = mk[1][m, j, i] * ζ + mk[4][m, j, i] * x + mk[7][m, j, i] * y - mk[10][m, j, i] * d
                ly = mk[2][m, j, i] * ζ + mk[5][m, j, i] * x + mk[8][m, j, i] * y - mk[11][m, j, i] * d
                lz = mk[3][m, j, i] * ζ + mk[6][m, j, i] * x + mk[9][m, j, i] * y - mk[12][m, j, i] * d
                if m >= 2
                    h = 0.5 * pr.sf[m-1, j, i]
                    mx[m-1, j, i] = h * (ax + lx); my[m-1, j, i] = h * (ay + ly); mz[m-1, j, i] = h * (az + lz)
                end
                ax = lx; ay = ly; az = lz
            end
            mx[n1, j, i] = my[n1, j, i] = mz[n1, j, i] = 0.0
        end
    end
    return mx, my, mz
end

"""ch: `Jm!` from the δL of the nodes that `ch_jvp!` leaves (:ch_dl*): δ(eL) = e δL − eL δu, δM̃_f = s_f (δ(eL)_k + δ(eL)_k+1)/2."""
function Jm_ch!(pr::TP, mx, my, mz)
    n1 = pr.n1; du = scratch(pr, 4); mk = pr.mk; d = size(du); ee = buf(pr, :ch_e, d...)
    dLx = buf(pr, :ch_dlx, d...); dLy = buf(pr, :ch_dly, d...); dLz = buf(pr, :ch_dlz, d...)
    @cols i j pr.nx pr.ny begin
        @inbounds begin
            ax = 0.0; ay = 0.0; az = 0.0
            for m in 1:n1
                e = ee[m, j, i]; δ = du[m, j, i]
                lx = e * dLx[m, j, i] - mk[10][m, j, i] * δ; ly = e * dLy[m, j, i] - mk[11][m, j, i] * δ
                lz = e * dLz[m, j, i] - mk[12][m, j, i] * δ
                if m >= 2
                    h = 0.5 * pr.sf[m-1, j, i]
                    mx[m-1, j, i] = h * (ax + lx); my[m-1, j, i] = h * (ay + ly); mz[m-1, j, i] = h * (az + lz)
                end
                ax = lx; ay = ly; az = lz
            end
            mx[n1, j, i] = my[n1, j, i] = mz[n1, j, i] = 0.0
        end
    end
    return mx, my, mz
end

"""withM, in place: (jx, jy, jz, mx, my, mz) ← wf K (δr̃, δM̃) per face (`model_grad`; row n1 zero)."""
function model_weight!(pr::TP, jx, jy, jz, mx, my, mz)
    wf = pr.wf; n1 = pr.n1
    @cols i j pr.nx pr.ny begin
        @inbounds begin
            for f in 1:n1-1
                w = wf[f]
                a1, a2, a3, a4, a5, a6 = model_grad(pr, f, j, i, jx[f, j, i], jy[f, j, i], jz[f, j, i], mx[f, j, i], my[f, j, i], mz[f, j, i])
                jx[f, j, i] = w * a1; jy[f, j, i] = w * a2; jz[f, j, i] = w * a3
                mx[f, j, i] = w * a4; my[f, j, i] = w * a5; mz[f, j, i] = w * a6
            end
            jx[n1, j, i] = jy[n1, j, i] = jz[n1, j, i] = mx[n1, j, i] = my[n1, j, i] = mz[n1, j, i] = 0.0
        end
    end
end

"""bup: db = δ ln β_f = (δu_k + δu_k+1)/2 per face (row n1 zero), from the δ ln P that Jop! leaves in scratch 4 (zero
on the cut level)."""
function Jb!(pr::TP, db)
    n1 = pr.n1; du = scratch(pr, 4)
    @cols i j pr.nx pr.ny begin
        @inbounds begin
            for f in 1:n1-1; db[f, j, i] = 0.5 * (du[f, j, i] + du[f+1, j, i]); end
            db[n1, j, i] = 0.0
        end
    end
    return db
end

"""bup, in place: (jx, jy, jz, mx, my, mz, db) ← wf K′ (δr̃, δM̃, δ ln β) per face (`model_gradb`; row n1 zero)."""
function model_weightb!(pr::TP, jx, jy, jz, mx, my, mz, db)
    wf = pr.wf; n1 = pr.n1
    @cols i j pr.nx pr.ny begin
        @inbounds begin
            for f in 1:n1-1
                w = wf[f]
                a1, a2, a3, a4, a5, a6, a7 = model_gradb(pr, f, j, i, jx[f, j, i], jy[f, j, i], jz[f, j, i], mx[f, j, i], my[f, j, i],
                                                         mz[f, j, i], db[f, j, i])
                jx[f, j, i] = w * a1; jy[f, j, i] = w * a2; jz[f, j, i] = w * a3
                mx[f, j, i] = w * a4; my[f, j, i] = w * a5; mz[f, j, i] = w * a6; db[f, j, i] = w * a7
            end
            jx[n1, j, i] = jy[n1, j, i] = jz[n1, j, i] = mx[n1, j, i] = my[n1, j, i] = mz[n1, j, i] = db[n1, j, i] = 0.0
        end
    end
end

"""J v of the balance model's residual rows (legacy: Jop!; face models: Jfull!, and withM δM̃ by Jm! into the buffers
:jb_m* that `wnorm2` reads; bup also δ ln β into :jb_b)."""
function Jbal!(pr::TP, jx, jy, jz, v)
    faces(pr) || return Jop!(pr, jx, jy, jz, v)
    Jfull!(pr, jx, jy, jz, v)
    withM(pr) && Jm!(pr, buf(pr, :jb_mx, size(jx)...), buf(pr, :jb_my, size(jx)...), buf(pr, :jb_mz, size(jx)...))
    pr.bup && Jb!(pr, buf(pr, :jb_b, size(jx)...))
    return jx, jy, jz
end

"""out = Jᵀ W R at the evaluated state, the gradient of Φ/2 (legacy weights wc, wf; :full: wf on every face component)."""
function wgrad!(pr::TP, out)
    faces(pr) || return JTop!(pr, out, pr.Rx .* pr.wc, pr.Ry .* pr.wc, pr.Rz .* vcat(pr.wf, 0.0))
    d = size(pr.Fx)
    gx = buf(pr, :wg_x, d...); gy = buf(pr, :wg_y, d...); gz = buf(pr, :wg_z, d...)
    tmap!(identity, gx, pr.Fx); tmap!(identity, gy, pr.Fy); tmap!(identity, gz, pr.Fz)
    withM(pr) || return (face_weight!(pr, gx, gy, gz); JTfull!(pr, out, gx, gy, gz))
    hx = tmap!(identity, buf(pr, :wg_mx, d...), pr.Mx); hy = tmap!(identity, buf(pr, :wg_my, d...), pr.My)
    hz = tmap!(identity, buf(pr, :wg_mz, d...), pr.Mz)
    if pr.bup                                                     # Jᵀ wf K′ (r̃, M̃, 0): with the β part Dᵀ rows
        hb = zbuf(pr, :wg_b, d...)
        model_weightb!(pr, gx, gy, gz, hx, hy, hz, hb)
        return JTfull!(pr, out, gx, gy, gz, hx, hy, hz, hb)
    end
    model_weight!(pr, gx, gy, gz, hx, hy, hz)                     # Jᵀ wf K (r̃, M̃)
    return JTfull!(pr, out, gx, gy, gz, hx, hy, hz)
end

""":full, in place: (jx, jy, jz) ← wf (jx, jy, jz) per face (row n1 zero)."""
function face_weight!(pr::TP, jx, jy, jz)
    wf = pr.wf; n1 = pr.n1
    @cols i j pr.nx pr.ny begin
        @inbounds begin
            for f in 1:n1-1
                jx[f, j, i] *= wf[f]; jy[f, j, i] *= wf[f]; jz[f, j, i] *= wf[f]
            end
            jx[n1, j, i] = jy[n1, j, i] = jz[n1, j, i] = 0.0
        end
    end
end

"""Σ w (Jδ)² of Jbal! output (the weights of Φ; withM: Σ wf (δr̃, δM̃)·K (δr̃, δM̃), δM̃ from the buffers of Jbal!)."""
function wnorm2(pr::TP, jx, jy, jz)
    acc = zeros(size(jx, 2), size(jx, 3)); fu = faces(pr); mm = withM(pr)
    mx = mm ? buf(pr, :jb_mx, size(jx)...) : jx; my = mm ? buf(pr, :jb_my, size(jx)...) : jx; mz = mm ? buf(pr, :jb_mz, size(jx)...) : jx
    bu = pr.bup; db = bu ? buf(pr, :jb_b, size(jx)...) : jx
    @cols i j size(jx, 3) size(jx, 2) begin
        a = 0.0
        @inbounds for m in 1:pr.n1
            fu || (a += pr.wc[m] * (jx[m, j, i]^2 + jy[m, j, i]^2))
            m < pr.n1 || continue
            if bu
                a1, a2, a3, a4, a5, a6, a7 = model_gradb(pr, m, j, i, jx[m, j, i], jy[m, j, i], jz[m, j, i], mx[m, j, i], my[m, j, i],
                                                         mz[m, j, i], db[m, j, i])
                a += pr.wf[m] * (a1 * jx[m, j, i] + a2 * jy[m, j, i] + a3 * jz[m, j, i] + a4 * mx[m, j, i] + a5 * my[m, j, i] +
                                 a6 * mz[m, j, i] + a7 * db[m, j, i])
            elseif mm
                a1, a2, a3, a4, a5, a6 = model_grad(pr, m, j, i, jx[m, j, i], jy[m, j, i], jz[m, j, i], mx[m, j, i], my[m, j, i], mz[m, j, i])
                a += pr.wf[m] * (a1 * jx[m, j, i] + a2 * jy[m, j, i] + a3 * jz[m, j, i] + a4 * mx[m, j, i] + a5 * my[m, j, i] + a6 * mz[m, j, i])
            else
                a += pr.wf[m] * (fu ? jx[m, j, i]^2 + jy[m, j, i]^2 + jz[m, j, i]^2 : jz[m, j, i]^2)
            end
        end
        acc[j, i] = a
    end
    return gsum(pr.par, sum(acc))
end

function Aop!(pr::TP, out, v)
    jx = scratch(pr, 1); jy = scratch(pr, 2); jz = scratch(pr, 3)
    n1 = pr.n1; wc = pr.wc; wf = pr.wf
    if withM(pr)
        Jfull!(pr, jx, jy, jz, v)
        d = size(jx); mx = buf(pr, :ap_mx, d...); my = buf(pr, :ap_my, d...); mz = buf(pr, :ap_mz, d...)
        Jm!(pr, mx, my, mz)
        if pr.bup
            db = Jb!(pr, buf(pr, :ap_b, d...))
            model_weightb!(pr, jx, jy, jz, mx, my, mz, db)
            JTfull!(pr, out, jx, jy, jz, mx, my, mz, db)
        else
            model_weight!(pr, jx, jy, jz, mx, my, mz)
            JTfull!(pr, out, jx, jy, jz, mx, my, mz)
        end
    elseif faces(pr)
        Jfull!(pr, jx, jy, jz, v)
        @cols i j pr.nx pr.ny begin
            @inbounds for f in 1:n1-1
                jx[f, j, i] *= wf[f]; jy[f, j, i] *= wf[f]; jz[f, j, i] *= wf[f]
            end
        end
        JTfull!(pr, out, jx, jy, jz)
    else
        Jop!(pr, jx, jy, jz, v)
        @cols i j pr.nx pr.ny begin
            @inbounds for m in 1:n1
                jx[m, j, i] *= wc[m]; jy[m, j, i] *= wc[m]; jz[m, j, i] *= m < n1 ? wf[m] : 0.0
            end
        end
        JTop!(pr, out, jx, jy, jz)
    end
    ereg = pr.ereg; mlm = pr.mlm; dlm = pr.dlm
    @cols i j pr.nx pr.ny begin
        @inbounds for m in 1:n1
            o = out[m, j, i] + ereg[m] * v[m, j, i]
            mlm > 0 && (o += mlm * dlm[m, j, i] * v[m, j, i])
            out[m, j, i] = o
        end
    end
    return out
end

"""Preconditioner at the current state and regularisation of `pr`: :fourier, the layer-median operator A + s² B per
horizontal mode, diagonalised (M⁻¹ = Qᵀ diag(1/(1 + s²λ)) Q); :block, the exact column blocks (block Jacobi);
:hybrid, both added, the Fourier part on the modes |k| ≤ klow only (the large scales, which block Jacobi cannot
propagate and which barely show in the residual: HSEMHS-Scripts/design/tau/SOLVER_TIME_DESIGN.md D3c). With Marquardt damping
(mlm > 0) the Fourier part adds mlm × the layer medians of diag(JᵀWJ) unless `pr.fdamp` is false. :full: the same
layer-median rows on the faces, horizontal s̄_f ((Gh_f + Gh_f+1)/2 − q̄_f (S_f + S_f+1)/2) and vertical ρ̄ (Gz − q̄ (S_f −
S_f+1)) (ρ̄, q̄, s̄ the layer medians of s_f/Δz_f, Rz_f/Δz_f and s_f), all weighted by wf. The Cartesian −z̄ δr̃_z of the
horizontal rows only through its square: the vertical row weighted by 1 + the layer median of |z̄|² (the cross terms
with the horizontal rows change sign with z̄ across a layer; on the 11×12 τ fixture this cuts CG by 8–19 %, the q̄
term changes it by ≤ 2 % but makes the preconditioner exact on a horizontally uniform cube). withM: the rows of r̃ with
the layer medians of the diagonal of its metric K (`model_diag`: K_zz on the vertical row, (K_xx + K_yy)/2 on the
horizontal ones and on the z̄ part); the h–z coupling of K (b not along an axis) and the M̃ rows (the Lorentz force
through the heights, not in the legacy rows either, and −M̃ δ ln P, whose horizontal parts change sign across a layer)
are left out."""
function setprec!(pr::TP)
    pr.prec == :fourier || colblocks!(pr)
    pr.prec == :block && return pr
    n1 = pr.n1; par = pr.par; sq = pr.sq
    aχ = gmedians(par, sq ? pr.hqa : pr.aχ); dw = gmedians(par, sq ? pr.rqa : pr.dw); W = gmedians(par, pr.W)
    hb = sq ? gmedians(par, pr.hqb) : aχ; db = sq ? gmedians(par, pr.rqb) : dw     # sq: the Simpson coefficients per face
    Gz = zeros(n1 - 1, n1)
    for f in 1:n1-1
        h = pr.dl[node(pr, f)] / 2
        Gz[f, f+1] = sq ? 1 - db[f] : 1 - h * dw[f+1]
        f >= 2 && (Gz[f, f] = sq ? -1 - dw[f] : -1 - h * dw[f])
    end
    S = zeros(n1, n1)                                          # δz_m = δc + Σ S[m, m'] δu_m' (δc at the reference node)
    mr = href(pr)
    for m in 1:n1
        S[m, 1] = 1.0
        for f in (m >= mr ? (mr:m-1) : (m:mr-1))
            h = (m >= mr ? 1 : -1) * pr.dl[node(pr, f)] / 2
            sg = m >= mr ? 1 : -1
            f >= 2 && (S[m, f] += sq ? sg * aχ[f] : h * aχ[f])
            S[m, f+1] += sq ? sg * hb[f] : h * aχ[f+1]
        end
    end
    # ch: δR_x = −∂_x(δu − s δz) with s the slope of ln P along z (layer median of the four neighbours'), in place of −W
    sl = pr.ch ? gmedians(par, buf(pr, :ch_su, size(pr.W)...)) : W
    Gh = pr.ch ? sl .* S : -(W .* S); for m in 2:n1; Gh[m, m] -= 1; end
    d = pr.fdamp && pr.mlm > 0 ? pr.ereg .+ pr.mlm .* gmedians(par, pr.dlm) : pr.ereg   # the damping of Aop!, layer medians
    if faces(pr)                                                # the face rows (δΔz_f = (S_f − S_f+1) δ)
        ρ = gmedians(par, pr.fr); q = gmedians(par, pr.fq); sb = gmedians(par, pr.sf)
        Hf = zeros(n1 - 1, n1)                                 # s̄ (Ḡh − q̄ S̄): the Cartesian −r̃_z δz̄ with r̃_z = s q
        for f in 1:n1-1
            for l in 1:n1; Hf[f, l] = sb[f] / 2 * (Gh[f, l] + Gh[f+1, l] - (pr.ch ? 0.0 : q[f]) * (S[f, l] + S[f+1, l])); end
            for l in 1:n1; Gz[f, l] = ρ[f] * (Gz[f, l] - q[f] * (S[f, l] - S[f+1, l])); end
        end
        z2 = gmedians(par, pr.zbx .^ 2 .+ pr.zby .^ 2)[1:n1-1]        # −z̄ δr̃_z: its square on the vertical row
        kzz, khh = withM(pr) ? model_diag(pr) : (ones(n1 - 1), ones(n1 - 1))
        A = Gz' * Diagonal(pr.wf .* (kzz .+ khh .* z2)) * Gz + Diagonal(d)
        B = Hf' * Diagonal(pr.wf .* khh) * Hf
        if pr.bup                                               # δ ln β_f = (δu_f + δu_f+1)/2: its diagonal metric only
            Gb = zeros(n1 - 1, n1); for f in 1:n1-1; f >= 2 && (Gb[f, f] = 0.5); Gb[f, f+1] = 0.5; end
            A += Gb' * Diagonal(pr.wf .* model_bdiag(pr)) * Gb
        end
    else
        A = Gz' * Diagonal(pr.wf) * Gz + Diagonal(d)
        B = Gh' * Diagonal(pr.wc) * Gh
    end
    Li = inv(Matrix(cholesky(Symmetric(A)).L))
    E = eigen(Symmetric(Li * B * Li'))
    Q = E.vectors' * Li
    pr.Q = ComplexF64.(Q); pr.Qt = ComplexF64.(Matrix(Q')); pr.λ = max.(E.values, 0.0)
end

"""withM: layer medians of the r̃ part of the face metric K, K_zz = b_z² + (α² + e²)(1 − b_z²) and (K_xx + K_yy)/2 (1 for
:suppressed), for the Fourier rows (`setprec!`)."""
function model_diag(pr::TP)
    n1 = pr.n1; kz = buf(pr, :md_z, n1, pr.ny, pr.nx); kh = buf(pr, :md_h, n1, pr.ny, pr.nx)
    @cols i j pr.nx pr.ny begin
        @inbounds for f in 1:n1
            bz2 = pr.bfz[f, j, i]^2; t = pr.mal[f, j, i]^2 + pr.mee[f, j, i]^2
            kz[f, j, i] = bz2 + t * (1 - bz2); kh[f, j, i] = ((1 - bz2) + t * (1 + bz2)) / 2
        end
    end
    pr.bal == :suppressed && return ones(n1 - 1), ones(n1 - 1)
    return gmedians(pr.par, kz)[1:n1-1], gmedians(pr.par, kh)[1:n1-1]
end

"""bup: layer medians of the ln β–ln β entry of the face Gram (`model_gradb`), α′²|P⊥r̃|² + e′²|P⊥G̃|², for `setprec!`."""
function model_bdiag(pr::TP)
    n1 = pr.n1; kb = buf(pr, :md_b, n1, pr.ny, pr.nx)
    @cols i j pr.nx pr.ny begin
        @inbounds for f in 1:n1
            bx = pr.bfx[f, j, i]; by = pr.bfy[f, j, i]; bz = pr.bfz[f, j, i]
            rx = pr.Fx[f, j, i]; ry = pr.Fy[f, j, i]; rz = pr.Fz[f, j, i]
            gx = rx - pr.Mx[f, j, i]; gy = ry - pr.My[f, j, i]; gz = rz - pr.Mz[f, j, i]
            p = bx * rx + by * ry + bz * rz; q = bx * gx + by * gy + bz * gz
            kb[f, j, i] = pr.mad[f, j, i]^2 * ((rx - p * bx)^2 + (ry - p * by)^2 + (rz - p * bz)^2) +
                          pr.med[f, j, i]^2 * ((gx - q * bx)^2 + (gy - q * by)^2 + (gz - q * bz)^2)
        end
    end
    return gmedians(pr.par, kb)[1:n1-1]
end

function Minv!(pr::TP, out, r)
    pr.prec == :block && return block_solve!(out, pr.blk, r)
    if pr.prec == :hybrid
        b = block_solve!(buf(pr, :minv_block, size(out)...), pr.blk, r)
        fourier_minv!(pr, out, r)
        out .+= b
        return out
    end
    return fourier_minv!(pr, out, r)
end

function fourier_minv!(pr::TP, out, r)
    n1 = pr.n1
    T = fwd!(pr.S, pr.par, r)
    X = reshape(T, n1, :)
    size(pr.Yh) == size(X) || (pr.Yh = similar(X))
    Y = pr.Yh; Q = pr.Q; Qt = pr.Qt; s2 = pr.s2; wk = pr.wk; λ = pr.λ
    nc = size(X, 2); len = cld(nc, max(1, min(nc, 4 * Threads.nthreads())))
    Threads.@threads :dynamic for c0 in 1:len:nc                  # Q X, the modal scaling and Qᵀ Y per chunk of modes
        cr = c0:min(c0 + len - 1, nc)
        @views mul!(Y[:, cr], Q, X[:, cr])
        @inbounds for col in cr
            s = s2[col]; w = wk[col]
            for m in 1:n1
                Y[m, col] *= w / (1 + s * λ[m])
            end
        end
        @views mul!(X[:, cr], Qt, Y[:, cr])
    end
    bwd!(pr.S, pr.par, out)
    return out
end

"""
    colblocks!(pr)

Block-Jacobi preconditioner (HSEMHS-Scripts/design/tau/SOLVER_TIME_DESIGN.md D3b): the diagonal blocks Σ_R J_RPᵀ W J_RP + diag(ereg)
of JᵀWJ + ereg, one n₁ × n₁ block per column P, assembled from the Jacobian coefficients of the evaluated state and
Cholesky-factored into pr.blk (`chol_shift!`). The rows R that depend on column P are its own and, through the centred
differences (no self term), those of its four horizontal neighbours: ∂_x of ln P and of the heights, X = ∂_xδz and
Y = ∂_yδz in the Lorentz terms and, in the vertical balance, R̄_h. Needs NX, ny ≥ 3 (distinct neighbours; tp_setup
falls back to :fourier). The field-dependent terms that stall the Fourier preconditioner (the slant, B gradients) are exact here.
:full: the same level rows, mapped onto the faces of their column R as Jfull! does (r̃_h = s_f,R (R_h,f + R_h,f+1)/2;
r̃_z = (s_f/Δz_f)_R (Rz_f − (Rz_f/Δz_f) δΔz_f), the δΔz term in P's own rows only; the Cartesian −z̄_R δr̃_z, and
−r̃_z,R δz̄ in the neighbours' rows), every component weighted by wf: the exact diagonal blocks of J̃ᵀWJ̃ + ereg, the
per-column s_f, s_f/Δz_f and z̄ the layer-median Fourier rows lose. withM: the rows of δM̃ too (P's own: eL_ζ ζ − eL δ ln P;
the neighbours': eL_X or eL_Y of R times the step's weight on δz_P), with the face metric K of the row's column
(`addgram_model!`).
"""
function colblocks!(pr::TP)
    n1, ny, nx = pr.n1, pr.ny, pr.nx; par = pr.par
    size(pr.blk) == (n1, n1, ny, nx) || (pr.blk = zeros(n1, n1, ny, nx))
    size(pr.dlm) == (n1, ny, nx) || (pr.dlm = zeros(n1, ny, nx))
    vt = vertical(pr); tx = pr.tx; ty = pr.ty; mr = href(pr); fu = faces(pr); sq = pr.sq; chd = pr.ch
    Wh = xhalo(par, pr.W); vdh = xhalo(par, pr.vd)
    Xxh = chd ? Wh : xhalo(par, pr.pXx); Xyh = chd ? Wh : xhalo(par, pr.pXy); zXh = chd ? Wh : xhalo(par, pr.zX)
    chx = chd ? ch_halos(pr) : nothing                          # ch: the x neighbours' brackets toward P and their data
    st = chd ? chstate(pr) : nothing                            # ch: the state of `herm3`
    qah = sq && !chd ? xhalo(par, pr.lqa) : Wh; qbh = sq && !chd ? xhalo(par, pr.lqb) : Wh   # sq: R's ∫ a weights
    sfh = fu ? xhalo(par, pr.sf) : Wh; frh = fu ? xhalo(par, pr.fr) : Wh       # :full: face scales of the x neighbours
    Fzh = fu ? xhalo(par, pr.Fz) : Wh; zbxh = fu ? xhalo(par, pr.zbx) : Wh; zbyh = fu ? xhalo(par, pr.zby) : Wh
    mm = withM(pr); mk = pr.mk                                  # withM: the x neighbours' eL_X and face maps
    mXh = mm && !chd ? [xhalo(par, mk[a]) for a in 4:6] : [Wh]; kph = mm ? [xhalo(par, A) for A in (pr.bfx, pr.bfy, pr.bfz, pr.mal, pr.mcc, pr.mee)] : [Wh]
    hf = [pr.dl[node(pr, f)] / 2 for f in 1:n1-1]
    wh = fu ? vcat(pr.wf, 0.0) : pr.wc                          # weights of the horizontal rows (:full: faces, row n1 zero)
    nfail = Threads.Atomic{Int}(0)
    @cols i j nx ny begin
        Zm = zeros(n1, n1); Zt = zeros(n1, n1)                  # δz = Zm v; ζ = Zt v
        Jx = zeros(n1, n1); Jy = zeros(n1, n1); Jz = zeros(n1, n1 - 1); T = zeros(n1, n1)   # rows stored as columns
        cW = zeros(n1); c1 = zeros(n1); c2 = zeros(n1); cT = zeros(n1); cV = zeros(n1)        # neighbour coefficients
        cS = zeros(n1); cR = zeros(n1)                                                        # :full: s_f, s_f/Δz_f of R
        cF = zeros(n1); cZx = zeros(n1); cZy = zeros(n1)                                      # :full: r̃_z, z̄x, z̄y of R
        cQa = zeros(n1); cQb = zeros(n1)                                                      # sq: lqa, lqb of R
        Mx = zeros(n1, n1); My = zeros(n1, n1); Mz = zeros(n1, n1)                            # withM: rows of δM̃
        cL = zeros(n1, 3); cK = zeros(n1, 6); G6 = zeros(n1, 6)                               # withM: R's eL_X|Y, maps; scratch
        G7 = zeros(pr.bup ? n1 : 0, 7)                                                        # bup: scratch
        Bc = zeros(n1, n1)                                                                    # the block before chol_shift!
    end begin
        @inbounds begin
            B = @view pr.blk[:, :, j, i]; fill!(B, 0.0)
            fill!(Zm, 0.0); Zm[1, mr] = 1.0                     # Zm[:, m] = row m of the δz map (transposed)
            for f in mr:n1-1                                    # down from the reference node
                for l in 1:f; Zm[l, f+1] = Zm[l, f]; end
                f >= 2 && (Zm[f, f+1] += sq ? pr.hqa[f, j, i] : hf[f] * pr.aχ[f, j, i])
                Zm[f+1, f+1] += sq ? pr.hqb[f, j, i] : hf[f] * pr.aχ[f+1, j, i]
            end
            for f in mr-1:-1:1                                  # up from it to the cut
                for l in 1:n1; Zm[l, f] = Zm[l, f+1]; end
                f >= 2 && (Zm[f, f] -= sq ? pr.hqa[f, j, i] : hf[f] * pr.aχ[f, j, i])
                Zm[f+1, f] -= sq ? pr.hqb[f, j, i] : hf[f] * pr.aχ[f+1, j, i]
            end
            for m in 1:n1
                a, b = m == n1 ? (n1 - 1, n1) : (m == 1 ? 1 : m - 1, m + 1)
                d = pr.zden[m, j, i]
                for l in 1:n1; Zt[l, m] = (Zm[l, a] - Zm[l, b]) / d; end
            end
            # rows of column P itself
            if chd                                              # ch: δz_P and ζ terms of the node (`ch_own`)
                for m in 1:n1
                    cx0, cy0, cT0, cxζ, cyζ, cTζ, L0x, L0y, L0z, Lζx, Lζy, Lζz = ch_own(pr, st, m, j, i)
                    for l in 1:n1
                        zm = Zm[l, m]; zt = Zt[l, m]
                        Jx[l, m] = cx0 * zm + cxζ * zt; Jy[l, m] = cy0 * zm + cyζ * zt; T[l, m] = cT0 * zm + cTζ * zt
                        mm && (Mx[l, m] = L0x * zm + Lζx * zt; My[l, m] = L0y * zm + Lζy * zt; Mz[l, m] = L0z * zm + Lζz * zt)
                    end
                end
            else
                for m in 1:n1, l in 1:n1
                    Jx[l, m] = pr.px[m, j, i] * Zt[l, m]; Jy[l, m] = pr.py[m, j, i] * Zt[l, m]; T[l, m] = pr.zζ[m, j, i] * Zt[l, m]
                end
            end
            for m in 2:n1; Jx[m, m] += pr.lx[m, j, i]; Jy[m, m] += pr.ly[m, j, i]; end
            for f in 1:n1-1
                for l in 1:n1; Jz[l, f] = sq ? pr.lqa[f, j, i] * T[l, f] + pr.lqb[f, j, i] * T[l, f+1] : hf[f] * (T[l, f] + T[l, f+1]); end
                f >= 2 && (Jz[f, f] += -1 - (sq ? pr.rqa[f, j, i] : hf[f] * pr.dw[f, j, i]))
                Jz[f+1, f] += 1 - (sq ? pr.rqb[f, j, i] : hf[f] * pr.dw[f+1, j, i])
                if vt
                    q = pr.vq[f, j, i]; vd = 0.5 * pr.vd[f, j, i]
                    for l in 1:n1
                        Jz[l, f] -= (Zm[l, f] - Zm[l, f+1]) * q + vd * (tx * (Jx[l, f] + Jx[l, f+1]) + ty * (Jy[l, f] + Jy[l, f+1]))
                    end
                end
            end
            if fu                                               # onto the faces, with the δΔz_f term of r̃_z and the
                for f in 1:n1-1                                 # Cartesian −z̄ δr̃_z (δz̄ has no term in P's own column)
                    s = 0.5 * pr.sf[f, j, i]; r = pr.fr[f, j, i]; q = pr.fq[f, j, i]; bx = pr.zbx[f, j, i]; by = pr.zby[f, j, i]
                    for l in 1:n1
                        Jz[l, f] = r * (Jz[l, f] - q * (Zm[l, f] - Zm[l, f+1]))
                        Jx[l, f] = s * (Jx[l, f] + Jx[l, f+1]) - bx * Jz[l, f]; Jy[l, f] = s * (Jy[l, f] + Jy[l, f+1]) - by * Jz[l, f]
                    end
                end
                for l in 1:n1; Jx[l, n1] = Jy[l, n1] = 0.0; end
            end
            if mm                                               # δM̃ of P's own faces: δ(eL) = eL_ζ ζ − eL δ ln P (X, Y: neighbours)
                for m in 1:n1, l in 1:n1
                    chd && break                                # ch: set with the own rows
                    zt = Zt[l, m]; Mx[l, m] = mk[1][m, j, i] * zt; My[l, m] = mk[2][m, j, i] * zt; Mz[l, m] = mk[3][m, j, i] * zt
                end
                for m in 2:n1; Mx[m, m] -= mk[10][m, j, i]; My[m, m] -= mk[11][m, j, i]; Mz[m, m] -= mk[12][m, j, i]; end
                face_rows!(Mx, My, Mz, @view(pr.sf[:, j, i]))
                for f in 1:n1
                    cK[f, 1] = pr.bfx[f, j, i]; cK[f, 2] = pr.bfy[f, j, i]; cK[f, 3] = pr.bfz[f, j, i]
                    cK[f, 4] = pr.mal[f, j, i]; cK[f, 5] = pr.mcc[f, j, i]; cK[f, 6] = pr.mee[f, j, i]
                end
                if pr.bup                                       # with δ ln β_f = (δu_f + δu_f+1)/2 (P's own levels)
                    addgram_modelb!(B, Jx, Jy, Jz, Mx, My, Mz, pr, j, i, G7)
                else
                    addgram_model!(B, Jx, Jy, Jz, Mx, My, Mz, pr.wf, cK, G6)
                end
            else
                addgram!(B, Jx, Jy, Jz, wh, pr.wf)
            end
            # rows of the four neighbours R: their centred differences take column P with weight s. Along x,
            # δR_x = −∂_xδu + (pXx − W) X + pXy-part in R_y, T from zX; along y the same with the roles of x and y swapped
            for nb in 1:4
                if chd                                          # ch: R's rows through its bracket in P's profile
                    ch_nbrows!(pr, chx, st, nb, j, i, Zm, Jx, Jy, Jz, T, Mx, My, Mz, cS, cR, cK, cL, hf)
                    if mm
                        face_rows!(Mx, My, Mz, cS)
                        addgram_model!(B, Jx, Jy, Jz, Mx, My, Mz, pr.wf, cK, G6)
                    else
                        addgram!(B, Jx, Jy, Jz, wh, pr.wf)
                    end
                    continue
                end
                if nb <= 2                                      # nb 1: R = P + x̂ (P is R's left neighbour)
                    s = (nb == 1 ? -1 : 1) / (2pr.dx); ii = nb == 1 ? i + 1 : i - 1
                    for m in 1:n1
                        if 1 <= ii <= nx
                            cW[m] = pr.W[m, j, ii]; c1[m] = pr.pXx[m, j, ii]; c2[m] = pr.pXy[m, j, ii]
                            cT[m] = pr.zX[m, j, ii]; cV[m] = pr.vd[m, j, ii]
                            sq && (cQa[m] = pr.lqa[m, j, ii]; cQb[m] = pr.lqb[m, j, ii])
                            fu && (cS[m] = pr.sf[m, j, ii]; cR[m] = pr.fr[m, j, ii]; cF[m] = pr.Fz[m, j, ii];
                                   cZx[m] = pr.zbx[m, j, ii]; cZy[m] = pr.zby[m, j, ii])
                            if mm
                                for a in 1:3; cL[m, a] = mk[3+a][m, j, ii]; end
                                cK[m, 1] = pr.bfx[m, j, ii]; cK[m, 2] = pr.bfy[m, j, ii]; cK[m, 3] = pr.bfz[m, j, ii]
                                cK[m, 4] = pr.mal[m, j, ii]; cK[m, 5] = pr.mcc[m, j, ii]; cK[m, 6] = pr.mee[m, j, ii]
                            end
                        else
                            h = ii > nx ? 2 : 1
                            cW[m] = Wh[h][m, j]; c1[m] = Xxh[h][m, j]; c2[m] = Xyh[h][m, j]; cT[m] = zXh[h][m, j]; cV[m] = vdh[h][m, j]
                            sq && (cQa[m] = qah[h][m, j]; cQb[m] = qbh[h][m, j])
                            fu && (cS[m] = sfh[h][m, j]; cR[m] = frh[h][m, j]; cF[m] = Fzh[h][m, j];
                                   cZx[m] = zbxh[h][m, j]; cZy[m] = zbyh[h][m, j])
                            if mm
                                for a in 1:3; cL[m, a] = mXh[a][h][m, j]; end
                                for a in 1:6; cK[m, a] = kph[a][h][m, j]; end
                            end
                        end
                    end
                    Ja, Jb = Jx, Jy                             # Ja: the component whose derivative is along the step
                else
                    s = (nb == 3 ? -1 : 1) / (2pr.dy); jj = nb == 3 ? (j == ny ? 1 : j + 1) : (j == 1 ? ny : j - 1)
                    for m in 1:n1
                        cW[m] = pr.W[m, jj, i]; c1[m] = pr.pYy[m, jj, i]; c2[m] = pr.pYx[m, jj, i]
                        cT[m] = pr.zY[m, jj, i]; cV[m] = pr.vd[m, jj, i]
                        sq && (cQa[m] = pr.lqa[m, jj, i]; cQb[m] = pr.lqb[m, jj, i])
                        fu && (cS[m] = pr.sf[m, jj, i]; cR[m] = pr.fr[m, jj, i]; cF[m] = pr.Fz[m, jj, i];
                               cZx[m] = pr.zbx[m, jj, i]; cZy[m] = pr.zby[m, jj, i])
                        if mm
                            for a in 1:3; cL[m, a] = mk[6+a][m, jj, i]; end
                            cK[m, 1] = pr.bfx[m, jj, i]; cK[m, 2] = pr.bfy[m, jj, i]; cK[m, 3] = pr.bfz[m, jj, i]
                            cK[m, 4] = pr.mal[m, jj, i]; cK[m, 5] = pr.mcc[m, jj, i]; cK[m, 6] = pr.mee[m, jj, i]
                        end
                    end
                    Ja, Jb = Jy, Jx
                end
                ds = s
                for m in 1:n1
                    ca = s * (c1[m] - cW[m]); cb = s * c2[m]; ct = s * cT[m]
                    for l in 1:n1; Ja[l, m] = ca * Zm[l, m]; Jb[l, m] = cb * Zm[l, m]; T[l, m] = ct * Zm[l, m]; end
                    m >= 2 && (Ja[m, m] -= s)
                end
                for f in 1:n1-1
                    vd = vt ? 0.5 * cV[f] : 0.0
                    for l in 1:n1
                        Jz[l, f] = (sq ? cQa[f] * T[l, f] + cQb[f] * T[l, f+1] : hf[f] * (T[l, f] + T[l, f+1])) -
                                   vd * (tx * (Jx[l, f] + Jx[l, f+1]) + ty * (Jy[l, f] + Jy[l, f+1]))
                    end
                end
                if fu                                           # R's faces (its δΔz does not involve P); the Cartesian
                    for f in 1:n1-1                             # terms −r̃_z δz̄ (δz̄ along the step: ds Zm) and −z̄ δr̃_z
                        sh = 0.5 * cS[f]; r = cR[f]; cf = 0.5 * ds * cF[f]
                        for l in 1:n1
                            Jz[l, f] *= r
                            Jx[l, f] = sh * (Jx[l, f] + Jx[l, f+1]) - cZx[f] * Jz[l, f]
                            Jy[l, f] = sh * (Jy[l, f] + Jy[l, f+1]) - cZy[f] * Jz[l, f]
                            Ja[l, f] -= cf * (Zm[l, f] + Zm[l, f+1])
                        end
                    end
                    for l in 1:n1; Jx[l, n1] = Jy[l, n1] = 0.0; end
                end
                if mm                                           # δM̃ of R's faces: eL_X (x step) or eL_Y (y step) of R × ds δz_P
                    for m in 1:n1, l in 1:n1
                        zz = ds * Zm[l, m]; Mx[l, m] = cL[m, 1] * zz; My[l, m] = cL[m, 2] * zz; Mz[l, m] = cL[m, 3] * zz
                    end
                    face_rows!(Mx, My, Mz, cS)
                    addgram_model!(B, Jx, Jy, Jz, Mx, My, Mz, pr.wf, cK, G6)
                else
                    addgram!(B, Jx, Jy, Jz, wh, pr.wf)
                end
            end
            for m in 1:n1
                pr.dlm[m, j, i] = B[m, m]
                B[m, m] += pr.ereg[m] + pr.mlm * B[m, m]
            end
            chol_shift!(B, Bc) >= 0 || Threads.atomic_add!(nfail, 1)
        end
    end
    gcount(par, nfail[]) == 0 || error("colblocks!: a column block is not positive definite")
    return pr
end

"""
ch, column blocks: coefficients of node m of column (j, i) on its own δz (Zm) and ζ (Zt): of R_x (cx0, cxζ), R_y, the
Lorentz part of the vertical rows T (× a for the trapezoid, `ch_jvp!`) and of e^−u L (withM; the δu terms are lx, ly,
−e L as before). δJ per unit δz from the slopes s_d of `herm3` (δD_x f ∋ (s_E − s_W)/(2dx) δz), per unit ζ (∂_z B_y,
−∂_z B_x, 0).
"""
@inline function ch_own(pr::TP, st, m, j, i)
    @inbounds begin
        k = node(pr, m); dx2 = 2pr.dx; dy2 = 2pr.dy
        e = buf(pr, :ch_e, pr.n1, pr.ny, pr.nx)[m, j, i]
        dbx = buf(pr, :ch_dbx, size(pr.z)...)[k, j, i]; dby = buf(pr, :ch_dby, size(pr.z)...)[k, j, i]
        bx = pr.Bx[k, j, i]; by = pr.By[k, j, i]; bz = pr.Bz[k, j, i]
        s1 = chh(pr, st..., m, j, i, 1)[3]; s2 = chh(pr, st..., m, j, i, 2)[3]; s3 = chh(pr, st..., m, j, i, 3)[3]; s4 = chh(pr, st..., m, j, i, 4)[3]
        J0x = (s3[3] - s4[3]) / dy2 / MU0; J0y = -(s1[3] - s2[3]) / dx2 / MU0; J0z = ((s1[2] - s2[2]) / dx2 - (s3[2] - s4[2]) / dy2) / MU0
        Jζx = dby / MU0; Jζy = -dbx / MU0
        L0x = e * (J0y * bz - J0z * by); L0y = e * (J0z * bx - J0x * bz); L0z = e * (J0x * by - J0y * bx)
        Lζx = e * (Jζy * bz); Lζy = e * (-Jζx * bz); Lζz = e * (Jζx * by - Jζy * bx)
        tf = pr.sq ? 1.0 : pr.a[m, j, i]
        return (-(s1[1] - s2[1]) / dx2 + L0x, -(s3[1] - s4[1]) / dy2 + L0y, tf * L0z, Lζx, Lζy, tf * Lζz, L0x, L0y, L0z, Lζx, Lζy, Lζz)
    end
end

"""ch, column blocks: x halos of what `ch_nbrows!` reads of the neighbours (their brackets toward the column: the E ones of
the left halo, the W ones of the right), as `colblocks!` does (allocating, once per preconditioner)."""
function ch_halos(pr::TP)
    par = pr.par; E(A) = xhalo(par, A)[1]; W(A) = xhalo(par, A)[2]; ee = buf(pr, :ch_e, pr.n1, pr.ny, pr.nx)
    sq = pr.sq; fu = faces(pr); mm = withM(pr)
    return (kl = E(pr.chk[1]), kr = W(pr.chk[2]), e = xhalo(par, ee), a = xhalo(par, pr.a),
            qa = sq ? xhalo(par, pr.lqa) : nothing, qb = sq ? xhalo(par, pr.lqb) : nothing,
            sf = fu ? xhalo(par, pr.sf) : nothing, fr = fu ? xhalo(par, pr.fr) : nothing,
            K = mm ? [xhalo(par, A) for A in (pr.bfx, pr.bfy, pr.bfz, pr.mal, pr.mcc, pr.mee)] : nothing)
end

"""
ch, column blocks: the rows of neighbour nb of column P = (j, i) (1: R = P + x̂, 2: P − x̂, 3: P + ŷ, 4: P − ŷ) that depend on
P's unknowns, through R's bracket in P's profile (direction d′ from R to P, sign σ = +1 for E, N): per node of R, `herm3`
on P's profile at R's node height gives the parts of δf in P's unknowns, U_v = Σ cf e_l (δ ln P of the levels, slots ≥ 2)
and Z_v = Σ cz Zm[:, l] for ln P and the two field components, so δD f ∋ σ (U_v + Z_v)/(2Δ) (`ch_jvp!`): level rows R_x,
R_y (Jx, Jy), T, e^−u L (Mx … Mz), then R's vertical rows (Jz: trapezoid or the Simpson weights lqa, lqb of R) and, for
the face models, R's faces (s_f, s_f/Δz_f; maps in cK; cS for `face_rows!`).
"""
function ch_nbrows!(pr::TP, chx, st, nb, j, i, Zm, Jx, Jy, Jz, T, Mx, My, Mz, cS, cR, cK, cL, hf)
    n1, ny, nx, kc, nt = pr.n1, pr.ny, pr.nx, pr.kc, pr.nt; sq = pr.sq; fu = faces(pr); mm = withM(pr)
    z, zh, U, uh, xh, yh, wh = st
    xd = nb <= 2; dp = nb == 1 ? 2 : nb == 2 ? 1 : nb == 3 ? 4 : 3; σ = dp == 1 || dp == 3 ? 1.0 : -1.0
    h2 = xd ? 2pr.dx : 2pr.dy
    ii = nb == 1 ? i + 1 : nb == 2 ? i - 1 : i; jj = nb == 3 ? (j == ny ? 1 : j + 1) : nb == 4 ? (j == 1 ? ny : j - 1) : j
    hs = !(1 <= ii <= nx); hh = ii > nx ? 2 : 1               # R in an x halo (2: right, 1: left)
    ee = buf(pr, :ch_e, n1, ny, nx)
    @inbounds for m in 1:n1
        k = node(pr, m)
        if hs
            a = unsafe_trunc(Int, hh == 2 ? chx.kr[m, j] : chx.kl[m, j]); zz = zh[k, j, hh]
            e = chx.e[hh][m, j]; ar = chx.a[hh][m, j]; bx = xh[k, j, hh]; by = yh[k, j, hh]; bz = wh[k, j, hh]
            if m < n1
                fu && (cS[m] = chx.sf[hh][m, j]; cR[m] = chx.fr[hh][m, j])
                sq && (cL[m, 1] = chx.qa[hh][m, j]; cL[m, 2] = chx.qb[hh][m, j])
            end
            if mm
                for c in 1:6; cK[m, c] = chx.K[c][hh][m, j]; end
            end
        else
            a = unsafe_trunc(Int, pr.chk[dp][m, jj, ii]); zz = z[k, jj, ii]
            e = ee[m, jj, ii]; ar = pr.a[m, jj, ii]; bx = pr.Bx[k, jj, ii]; by = pr.By[k, jj, ii]; bz = pr.Bz[k, jj, ii]
            if m < n1
                fu && (cS[m] = pr.sf[m, jj, ii]; cR[m] = pr.fr[m, jj, ii])
                sq && (cL[m, 1] = pr.lqa[m, jj, ii]; cL[m, 2] = pr.lqb[m, jj, ii])
            end
            if mm
                cK[m, 1] = pr.bfx[m, jj, ii]; cK[m, 2] = pr.bfy[m, jj, ii]; cK[m, 3] = pr.bfz[m, jj, ii]
                cK[m, 4] = pr.mal[m, jj, ii]; cK[m, 5] = pr.mcc[m, jj, ii]; cK[m, 6] = pr.mee[m, jj, ii]
            end
        end
        m == n1 && fu && (cS[m] = 1.0; cR[m] = 0.0)
        hc = xd ? herm3(z, zh, U, uh, pr.By, yh, pr.Bz, wh, zz, a, nt, j, i, 0, nx, ny) :
                  herm3(z, zh, U, uh, pr.Bx, xh, pr.Bz, wh, zz, a, nt, j, i, 0, nx, ny)
        l = hc[1]; cf = hc[4]; czu = hc[5]; czp = hc[6]; czq = hc[7]
        tf = sq ? 1.0 : ar; g = σ / h2
        for r in 1:n1
            zu = 0.0; zp = 0.0; zq = 0.0; uv = 0.0
            for s in 1:4
                n = chnode(l[s], kc); zr = Zm[r, n]
                zu += czu[s] * zr; zp += czp[s] * zr; zq += czq[s] * zr
                r == n && r >= 2 && (uv += cf[s])
            end
            # δJ: x step (0, −δD_x B_z, δD_x B_y), y step (δD_y B_z, 0, −δD_y B_x), δD f ∋ g (P part)/μ₀
            Jvx = xd ? 0.0 : g * zq / MU0; Jvy = xd ? -g * zq / MU0 : 0.0; Jvz = (xd ? g : -g) * zp / MU0
            Lx = e * (Jvy * bz - Jvz * by); Ly = e * (Jvz * bx - Jvx * bz); Lz = e * (Jvx * by - Jvy * bx)
            Jx[r, m] = (xd ? -g * (uv + zu) : 0.0) + Lx; Jy[r, m] = (xd ? 0.0 : -g * (uv + zu)) + Ly; T[r, m] = tf * Lz
            mm && (Mx[r, m] = Lx; My[r, m] = Ly; Mz[r, m] = Lz)
        end
    end
    @inbounds for f in 1:n1-1
        for l in 1:n1
            Jz[l, f] = sq ? cL[f, 1] * T[l, f] + cL[f, 2] * T[l, f+1] : hf[f] * (T[l, f] + T[l, f+1])
        end
    end
    if fu                                                       # R's faces (its δΔz does not involve P; no z̄ terms)
        @inbounds for f in 1:n1-1
            sh = 0.5 * cS[f]; r = cR[f]
            for l in 1:n1
                Jz[l, f] *= r
                Jx[l, f] = sh * (Jx[l, f] + Jx[l, f+1]); Jy[l, f] = sh * (Jy[l, f] + Jy[l, f+1])
            end
        end
        @inbounds for l in 1:n1; Jx[l, n1] = Jy[l, n1] = 0.0; end
    end
    return nothing
end

"""Level rows (stored as columns) onto the faces in place: column f ← s_f (column f + column f+1)/2; column n1 zero."""
function face_rows!(Mx, My, Mz, s)
    n1 = size(Mx, 1)
    @inbounds for f in 1:n1-1
        h = 0.5 * s[f]
        for l in 1:n1
            Mx[l, f] = h * (Mx[l, f] + Mx[l, f+1]); My[l, f] = h * (My[l, f] + My[l, f+1]); Mz[l, f] = h * (Mz[l, f] + Mz[l, f+1])
        end
    end
    @inbounds for l in 1:n1; Mx[l, n1] = My[l, n1] = Mz[l, n1] = 0.0; end
    return Mx, My, Mz
end

"""withM: B += Σ_f wf (J_r, J_M)_fᵀ K_f (J_r, J_M)_f (lower triangle; face f's rows stored as column f of Jx … Mz; K_f
from its maps cK[f, :] = (b, α, c, e), `model_grad`; G scratch (n1, 6))."""
function addgram_model!(B, Jx, Jy, Jz, Mx, My, Mz, wf, cK, G)
    n1 = size(B, 1)
    @inbounds for r in 1:n1-1
        w = wf[r]; bx = cK[r, 1]; by = cK[r, 2]; bz = cK[r, 3]; α = cK[r, 4]; c = cK[r, 5]; e = cK[r, 6]
        for b in 1:n1
            g = model_grad(bx, by, bz, α, c, e, Jx[b, r], Jy[b, r], Jz[b, r], Mx[b, r], My[b, r], Mz[b, r])
            for a in 1:6; G[b, a] = w * g[a]; end
        end
        for b in 1:n1
            g1 = G[b, 1]; g2 = G[b, 2]; g3 = G[b, 3]; g4 = G[b, 4]; g5 = G[b, 5]; g6 = G[b, 6]
            @simd for a in b:n1
                B[a, b] += Jx[a, r] * g1 + Jy[a, r] * g2 + Jz[a, r] * g3 + Mx[a, r] * g4 + My[a, r] * g5 + Mz[a, r] * g6
            end
        end
    end
    return B
end

"""bup: `addgram_model!` for the rows of column (j, i) itself, with δ ln β_f (row f: 1/2 on slots f ≥ 2 and f + 1) as the
seventh input of the face Gram (`model_gradb`); G scratch (n1, 7). The neighbours' rows have no δ ln β of P."""
function addgram_modelb!(B, Jx, Jy, Jz, Mx, My, Mz, pr::TP, j, i, G)
    n1 = size(B, 1)
    @inbounds for r in 1:n1-1
        w = pr.wf[r]
        for b in 1:n1
            jb = (b == r && r >= 2 ? 0.5 : 0.0) + (b == r + 1 ? 0.5 : 0.0)
            g = model_gradb(pr, r, j, i, Jx[b, r], Jy[b, r], Jz[b, r], Mx[b, r], My[b, r], Mz[b, r], jb)
            for a in 1:7; G[b, a] = w * g[a]; end
        end
        for b in 1:n1
            g1 = G[b, 1]; g2 = G[b, 2]; g3 = G[b, 3]; g4 = G[b, 4]; g5 = G[b, 5]; g6 = G[b, 6]; g7 = G[b, 7]
            for a in b:n1
                ja = (a == r && r >= 2 ? 0.5 : 0.0) + (a == r + 1 ? 0.5 : 0.0)
                B[a, b] += Jx[a, r] * g1 + Jy[a, r] * g2 + Jz[a, r] * g3 + Mx[a, r] * g4 + My[a, r] * g5 + Mz[a, r] * g6 + ja * g7
            end
        end
    end
    return B
end

"""B += Jxᵀ diag(wc) Jx + Jyᵀ diag(wc) Jy + Jzᵀ diag(wf) Jz (lower triangle; J rows stored as the columns of Jx, Jy, Jz)."""
function addgram!(B, Jx, Jy, Jz, wc, wf)
    n1 = size(B, 1)
    @inbounds for (J, w) in ((Jx, wc), (Jy, wc), (Jz, wf)), r in 1:size(J, 2)
        wr = w[r]
        for b in 1:n1
            t = wr * J[b, r]
            t == 0.0 && continue
            @simd for a in b:n1
                B[a, b] += t * J[a, r]
            end
        end
    end
    return B
end

"""In-place Cholesky of the lower triangle of B (B = L Lᵀ, L in the lower triangle); false if not positive definite."""
function chol_lower!(B)
    n = size(B, 1)
    @inbounds for k in 1:n
        d = B[k, k]
        d > 0 || return false
        d = sqrt(d); B[k, k] = d
        for a in k+1:n; B[a, k] /= d; end
        for b in k+1:n
            t = B[b, k]
            @simd for a in b:n
                B[a, b] -= t * B[a, k]
            end
        end
    end
    return true
end

"""
Cholesky of the lower triangle of B in place (`chol_lower!`), `Bc` scratch of its size. A block that is positive definite
in exact arithmetic (Gram + ereg) can fail in rounding when its rows span many decades (e.g. s_f/Δz_f of a column with
a hot top level, no cut); it is then factored with δ diag(B) added, δ = 1e-12, 1e-10, … ≤ 1e-2 (still SPD: only the
preconditioner changes). Returns 0 (no shift), the δ used, or −1 if none worked.
"""
function chol_shift!(B, Bc)
    n = size(B, 1)
    @inbounds for b in 1:n, a in b:n; Bc[a, b] = B[a, b]; end
    chol_lower!(B) && return 0.0
    for δ in (1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2)
        @inbounds for b in 1:n, a in b:n; B[a, b] = Bc[a, b]; end
        @inbounds for m in 1:n; B[m, m] += δ * Bc[m, m]; end
        chol_lower!(B) && return δ
    end
    return -1.0
end

"""out = (L Lᵀ)⁻¹ r per column, L the factors of `colblocks!`."""
function block_solve!(out, F, r)
    n1 = size(F, 1)
    @cols i j size(r, 3) size(r, 2) begin
        @inbounds begin
            L = @view F[:, :, j, i]
            for m in 1:n1; out[m, j, i] = r[m, j, i]; end
            for k in 1:n1                                       # L y = r
                y = out[k, j, i] / L[k, k]; out[k, j, i] = y
                for a in k+1:n1; out[a, j, i] -= L[a, k] * y; end
            end
            for k in n1:-1:1                                    # Lᵀ x = y
                t = out[k, j, i]
                for a in k+1:n1; t -= L[a, k] * out[a, j, i]; end
                out[k, j, i] = t / L[k, k]
            end
        end
    end
    return out
end

"""Residual summary by band of the axis (log10 τ or log10 m): RMS H̄|R_h| (horizontal) and H̄ R_z/Δz̄ (vertical), ≈ |F|/ρg
(of the level residuals, without the reliability)."""
function bands(pr::TP, lt, Hb, dzb)
    out = String[]; N = pr.ny * pr.par.NX
    for (lo, hi) in (pr.mass ? ((-9.0, -1.0), (-1.0, 0.0), (0.0, 1.0), (1.0, 2.0), (2.0, 9.0)) :
                     ((-9.0, -3.0), (-3.0, -2.0), (-2.0, -1.0), (-1.0, 0.0), (0.0, 9.0)))
        ms = [m for m in 1:pr.n1 if lo <= lt[node(pr, m)] < hi]
        isempty(ms) && continue
        h = sqrt(gsum(pr.par, sum(Hb[m]^2 * (pr.Rx[m, j, i]^2 + pr.Ry[m, j, i]^2) for m in ms, j in 1:pr.ny, i in 1:pr.nx)) / (length(ms) * N))
        fs = [f for f in ms if f < pr.n1]
        v = isempty(fs) ? NaN : sqrt(gsum(pr.par, sum((Hb[f] * pr.Rz[f, j, i] / dzb[f])^2 for f in fs, j in 1:pr.ny, i in 1:pr.nx)) / (length(fs) * N))
        push!(out, @sprintf("%s [%.0f, %.0f): horiz %.3f, vert %.3f", pr.mass ? "log m" : "log τ", lo, hi, h, v))
    end
    return join(out, "; ")
end

"""
    warm_start!(u, z0, kc, uprev, cprev[, ucol, zcol])

Start of a solve from a previous solution (HSEMHS-Scripts/design/tau/SOLVER_TIME_DESIGN.md D4): `u`, `z0` are the new column HSE
(levels above the cut and ln P at the fixed cut level kc are kept); `uprev` = ln P on levels kc … nt and `cprev` the
cut heights of the previous solution. Without `ucol`, ln P below the cut is the previous one shifted per column by the
change of ln P at the cut level, and the heights above the cut are moved as a block onto the previous cut height (D4a).
With the previous column HSE (`ucol` = its ln P on levels kc … nt, `zcol` its cut heights; D4b), the previous solution
is corrected by the column-HSE response to the change of T: u = uprev + (u − ucol) level by level, and the cut height
by the change of the column-HSE cut height.
"""
function warm_start!(u, z0, kc, uprev, cprev, ucol = nothing, zcol = nothing)
    nt = size(u, 1)
    @inbounds for i in axes(u, 3), j in axes(u, 2)
        if ucol === nothing
            d = u[kc, j, i] - uprev[1, j, i]
            for k in kc+1:nt
                u[k, j, i] = uprev[k-kc+1, j, i] + d
            end
            h = cprev[j, i] - z0[kc, j, i]
        else
            for k in kc+1:nt
                u[k, j, i] = uprev[k-kc+1, j, i] + (u[k, j, i] - ucol[k-kc+1, j, i])
            end
            h = cprev[j, i] - zcol[j, i]
        end
        for k in 1:kc
            z0[k, j, i] += h
        end
    end
    return u, z0
end

"""
Problem on the τ grid from the start heights z0 (the cut level from `logtau_cut`); returns (pr, c) with c the heights
of the cut level. Weights and regularisation are set by `solve_tau`; `evaluate!`, `Jop!` and `JTop!` work on `pr`.
"""
function tp_setup(par, tab, g, lt, lT, Bx, By, Bz, z0, dx, dy; logtau_cut = -4.0, S = nothing, mu = 1.0,
                  slant = (0.0, 0.0), balance = :vertical, precond = :fourier, klow = 8, mass = false, balance_model = :legacy,
                  suppress_beta_star = 0.5, aniso_p = 0.62, aniso_beta_star = 0.135, aniso_eps = 0.0, beta_update = :frozen,
                  vertical_quadrature = :trapezoid, horizontal_derivative = :tau_surface)
    nt, ny, nx = size(lT); NX = par.NX
    balance_model in BALANCE_MODELS || error("tp_setup: balance_model must be one of $BALANCE_MODELS, got :$balance_model")
    beta_errors(balance_model, aniso_eps, beta_update)
    operator_errors(vertical_quadrature, horizontal_derivative, mass, slant)
    sq = vertical_quadrature == :simpson4; chd = horizontal_derivative == :common_height
    kc = argmin(abs.(lt .- logtau_cut)); n1 = nt - kc + 1
    zrel = z0[1:kc, :, :] .- z0[kc:kc, :, :]
    c = z0[kc, :, :]
    nyh = ny ÷ 2 + 1
    S === nothing && (S = SlabFFT(par, n1, ny))
    (S.nk, S.ny, S.nxl) == (n1, ny, nx) || error("solve_tau: cached SlabFFT has sizes $((S.nk, S.ny, S.nxl)), expected $((n1, ny, nx))")
    sy2 = [sin(2π * (j - 1) / ny)^2 / dy^2 for j in 1:nyh]
    sx2 = [sin(2π * fftfreq(NX)[i])^2 / dx^2 for i in 1:NX]
    jr = S.jr[par.rank+1]
    s2 = vec([sx2[kx] + sy2[jr[1]+jl-1] for kx in 1:NX, jl in 1:length(jr)])   # T columns: (kx, local ky)
    prec = precond in (:block, :hybrid) && NX >= 3 && ny >= 3 ? precond : :fourier
    wk = prec == :hybrid ? vec([Float64((fftfreq(NX)[kx] * NX)^2 + (jr[1] + jl - 2)^2 <= klow^2) for kx in 1:NX, jl in 1:length(jr)]) :
         ones(length(s2))
    fm = balance_model != :legacy; mm = balance_model in (:suppressed, :anisotropic)
    Z() = zeros(n1, ny, nx); N3() = zeros(nt, ny, nx); F() = fm ? Z() : zeros(0, 0, 0); G() = mm ? Z() : zeros(0, 0, 0)
    B() = beta_update == :consistent ? Z() : zeros(0, 0, 0)
    Q() = sq ? Z() : zeros(0, 0, 0); C() = chd ? Z() : zeros(0, 0, 0)
    P() = chd ? zeros(0, 0, 0) : Z()                  # the τ-surface Lorentz coefficients (px … zY; withM mk 1–9): not with ch
    pr = TP(par, S, tab, g, nt, kc, n1, ny, nx, dx, dy, LN10 .* lt, diff(LN10 .* lt), lT, Bx, By, Bz, zrel, N3(),
            N3(), N3(), N3(), Z(), Z(), Z(), Z(), Z(), Z(), Z(), Z(), Z(), Z(),
            ones(n1), ones(n1 - 1), zeros(n1), zeros(ComplexF64, 0, 0), zeros(ComplexF64, 0, 0), Float64[], s2,
            zeros(ComplexF64, n1, NX * length(jr)), P(), P(), P(), P(), P(), P(), P(), P(), P(), ones(n1, ny, nx),
            Float64(mu), Float64(slant[1]), Float64(slant[2]), balance == :vertical, Z(), Z(),
            prec, zeros(0, 0, 0, 0), wk, zeros(0, 0, 0), 0.0, true, mass, Array{Float64,3}[],
            Dict{Symbol,Array{Float64,3}}(), kc, balance_model, (fm ? ones(n1, ny, nx) : zeros(0, 0, 0)),
            F(), F(), F(), F(), F(), F(), F(), [a <= 9 && chd ? zeros(0, 0, 0) : G() for a in 1:(mm ? 12 : 0)], G(), G(), G(), G(), G(), G(), G(), G(), G(), G(),
            Float64.((suppress_beta_star, aniso_p, aniso_beta_star, aniso_eps)),
            beta_update == :consistent, B(), B(), B(), B(), ones(n1 - 1),
            sq, Q(), Q(), Q(), Q(), Q(), Q(), chd, [C() for _ in 1:(chd ? 4 : 0)], [0, 0])
    pr.bup && face_lbf!(pr)
    return pr, c
end

const VERTICAL_QUADRATURES = (:trapezoid, :simpson4)
const HORIZONTAL_DERIVATIVES = (:tau_surface, :common_height)

"""InvalidInput unless the operators are known (resolved, not :auto) and the new ones are on the τ axis with vertical
columns (no slant)."""
function operator_errors(vq, hd, mass, slant)
    vq in VERTICAL_QUADRATURES || H.invalid("vertical_quadrature must be :trapezoid or :simpson4, got :$vq")
    hd in HORIZONTAL_DERIVATIVES || H.invalid("horizontal_derivative must be :tau_surface or :common_height, got :$hd")
    vq == :trapezoid && hd == :tau_surface && return nothing
    mass && H.invalid("vertical_quadrature = simpson4 and horizontal_derivative = common_height are implemented on the log10 τ axis only")
    Tuple(slant) == (0.0, 0.0) ||
        H.invalid("vertical_quadrature = simpson4 and horizontal_derivative = common_height are not implemented for the inclined geometry")
    return nothing
end

"""
`vertical_quadrature = :auto` and `horizontal_derivative = :auto` (the default of the drivers and the embedded API):
:simpson4 and :common_height for a run without a cut (k_c ≤ 2, as `resolve_reference`) on the τ axis with vertical
columns, :trapezoid and :tau_surface otherwise (bit-identical to before). Given values as given.
"""
resolve_operator(v::Symbol, new::Symbol, old::Symbol, kc::Integer, mass::Bool, slant) =
    v == :auto ? (kc <= 2 && !mass && Tuple(slant) == (0.0, 0.0) ? new : old) : v

"""InvalidInput unless `beta_update` is :frozen, or :consistent with the hybrid model (:anisotropic, aniso_eps > 0)."""
function beta_errors(balance_model, aniso_eps, beta_update)
    beta_update in (:frozen, :consistent) || H.invalid("beta_update must be :frozen or :consistent, got :$beta_update")
    beta_update == :consistent && !(balance_model == :anisotropic && aniso_eps > 0) &&
        H.invalid("beta_update = consistent is implemented for the hybrid model only (balance_model = anisotropic, aniso_eps > 0)")
    return nothing
end

const RELIABILITY = (:none, :logistic)

"""InvalidInput unless `reliability` is :none, or :logistic with the hybrid model on the τ axis (`mass` false) and
p > 0, 0 < R_min ≤ 1, finite log10 τ_c."""
function reliability_errors(balance_model, aniso_eps, reliability, mass, ltc, p, rmin)
    reliability in RELIABILITY || H.invalid("reliability must be :none or :logistic, got :$reliability")
    reliability == :none && return nothing
    balance_model == :anisotropic && aniso_eps > 0 ||
        H.invalid("reliability is implemented for the hybrid model only (balance_model = anisotropic, aniso_eps > 0)")
    mass && H.invalid("reliability is implemented on the log10 τ axis only (log τ is not the fixed axis of the mass modes)")
    isfinite(ltc) || H.invalid("reliability_logtau_c must be finite")
    isfinite(p) && p > 0 || H.invalid("reliability_p must be finite and > 0")
    0 < rmin <= 1 || H.invalid("reliability_min must be in (0, 1]")
    return nothing
end

"""R_f = R_min + (1 − R_min)/(1 + 10^(−p (log10 τ_f − log10 τ_c))) of the faces f = 1 … n1 − 1 below level kc of the axis
`lt`, log10 τ_f the mean of its two levels (R ≡ 1 exactly for R_min = 1)."""
reliability_factors(lt, kc, n1, ltc, p, rmin) =
    [rmin + (1 - rmin) / (1 + exp10(-p * ((lt[kc+f-1] + lt[kc+f]) / 2 - ltc))) for f in 1:n1-1]

"""R² of the ln P levels from the face factors R: max(R²_m−1, R²_m) (the faces of level m), 1 for slot 1 (the height)."""
level_r2(R, n1) = [m == 1 ? 1.0 : max(R[m-1]^2, m < n1 ? R[m]^2 : 0.0) for m in 1:n1]

"""The reliability `R` (per face) on the rows of the evaluated weights, pr.rel = R, pr.wf ← wf R², and on the regularisation
of the ln P levels, ereg_m ← ereg_m / R²_m (`level_r2`; slot 1, the height, unchanged): a level whose rows weigh R² is held
by a prior 1/R² times stronger, so that the ln P of unreliable levels, which the reliable rows of neighbouring columns
reach through the common heights, do not take large, unconstrained steps. Once per solve, after the weights are set."""
function reliability!(pr::TP, R)
    length(R) == pr.n1 - 1 || error("reliability!: $(length(R)) factors for $(pr.n1 - 1) faces")
    pr.rel = copy(R); pr.wf = pr.wf .* R .^ 2; pr.ereg = pr.ereg ./ level_r2(R, pr.n1)
    return pr
end

"""Log line of the reliability: face log10 τ and R² at the faces nearest a few axis values."""
function reliability_table(lt, kc, R)
    lf = [(lt[kc+f-1] + lt[kc+f]) / 2 for f in eachindex(R)]
    fs = unique([argmin(abs.(lf .- t)) for t in (-8.0, -7.0, -6.0, -5.5, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0)])
    return join([@sprintf("%.2f %.2e", lf[f], R[f]^2) for f in fs], " | ")
end

"""Weights of Φ (wc, wf: H̄² per volume) and the regularisation ereg from the evaluated state of `pr` (in a solve: the
start, fixed for the whole solve). H̄ and Δz̄ are the layer medians of P/(ρ g) and of the face heights' differences, or
`scales` = (H = H̄, dz = Δz̄) when given: the medians are not differentiable at the scale of a solver step once there are
many columns, so a solve that is differentiated across trials fixes them (`set_layer_scales!`). Returns (H̄, Δz̄ per face,
total weight)."""
function tp_weights!(pr::TP, g, dx; scales = nothing)
    par = pr.par; kc, n1, nt, ny = pr.kc, pr.n1, pr.nt, pr.ny
    scales === nothing || length(scales.H) == n1 && length(scales.dz) == n1 - 1 ||
        H.invalid("layer scales of $(length(scales.H)) layers for a problem of $n1 (cut level or axis changed)")
    # one assignment each: the comprehensions below capture them
    Hb = scales === nothing ? gmedians(par, 1 ./ (g .* pr.q)) : copy(scales.H)
    dzf = scales === nothing ? gmedians(par, pr.z[kc:nt-1, :, :] .- pr.z[kc+1:nt, :, :]) : copy(scales.dz)
    dzn = [m == 1 ? dzf[1] / 2 : m == n1 ? dzf[end] / 2 : (dzf[m-1] + dzf[m]) / 2 for m in 1:n1]
    pr.wc = dzn .* Hb .^ 2
    pr.wf = [Hb[f] * Hb[f+1] / dzf[f] for f in 1:n1-1]
    κ = 2π / (par.NX * dx)
    Wb = gmedians(par, pr.W)
    pr.ereg = 1e-2 * κ^2 .* vcat(sum(pr.wc .* Wb .^ 2), pr.wc[2:end])
    return Hb, dzf, (2 * sum(pr.wc) + sum(pr.wf)) * ny * par.NX
end

# EOS domain of `evaluate!`: ln P within the table. FEAS_MARGIN: the safety interval of `feas_scale` inside its edges
const FEAS_MARGIN = 2e-4

"""
Largest α ≤ ∞ that keeps every solved ln P of u + α δ inside its bound in the direction it moves (global). Two ln P
domains of the EOS table [Y₁, Y_end]: the table, which is the domain of `evaluate!`; and the safety interval, `margin`
(> 0) inside the table edges. Per moving cell (δ ≠ 0), against the edge it moves toward:
- before the safety bound: the fraction to that bound (this includes a cell outside the opposite edge moving inward,
  which the near edge does not limit: entry is left to `evaluate!` and the line search);
- in the strip between the safety bound and the table edge: the fraction to the edge;
- at or beyond the table edge: 0 (an outward step has no feasible fraction).
A non-finite ln P or δ in a moving cell gives 0. Cells that do not move are ignored; Inf when nothing limits. The
caller takes 0.99 of it, so a step never lands on a bound.
"""
function feas_scale(pr::TP, u, δ; margin = FEAS_MARGIN)
    margin > 0 || throw(ArgumentError("margin must be > 0"))
    Y1 = pr.tab.Y[1]; Y2 = pr.tab.Y[end]; a = Inf
    @inbounds for i in 1:pr.nx, j in 1:pr.ny, m in 2:pr.n1
        d = δ[m, j, i]; v = u[node(pr, m), j, i]
        d == 0 && continue
        (isfinite(d) && isfinite(v)) || (a = 0.0; continue)
        s, e = d > 0 ? (Y2 - margin, Y2) : (Y1 + margin, Y1)   # safety bound, table edge
        dist = (d > 0 ? v < s : v > s) ? s - v : (d > 0 ? v < e : v > e) ? e - v : 0.0
        a = min(a, dist / d)
    end
    return gmin(pr.par, a)
end

"""
Cells of (u, c) that `evaluate!` rejects (global counts): ln P below / above the table (`lo`, `hi`), other non-finite
states (`other`, e.g. T outside); and the cell furthest outside (largest distance in ln P from the nearer table edge):
global x, y, level, log τ, T, ln P, distance, `du` = its δ (when given); `logtau` is ln of the axis value (τ or m). For
diagnostics after a failed trial; collective.
"""
function eos_cells(pr::TP, u; δ = nothing)
    tab = pr.tab; Y1 = tab.Y[1]; Y2 = tab.Y[end]; gi = owned_x(pr.par)
    n = zeros(Int, 3); worst = fill(-Inf, 9)
    @inbounds for i in 1:pr.nx, j in 1:pr.ny, m in 1:pr.n1
        k = node(pr, m); lT = pr.lT[k, j, i]; lp = u[k, j, i]
        r, _, c0, _ = H.state(tab, lT, lp)
        isfinite(r + c0) && continue
        cls = lp < Y1 ? 1 : lp > Y2 ? 2 : 3
        n[cls] += 1
        dist = max(Y1 - lp, lp - Y2)
        dist > worst[7] && (worst .= (gi[i], j, k, pr.lτ[k], exp(lT), lp, dist, δ === nothing ? NaN : δ[m, j, i], 0.0))
    end
    n = [gcount(pr.par, x) for x in n]
    gw = gmax(pr.par, worst[7])
    mine = worst[7] == gw && gw > -Inf ? pr.par.rank : pr.par.nranks
    owner = round(Int, gmin(pr.par, mine))                # nranks: no rejected cell anywhere (w = 0 below)
    w = gsum(pr.par, pr.par.rank == owner ? worst : zeros(9))
    owner == pr.par.nranks && (w .= NaN; w[1:3] .= -1)
    return (lo = n[1], hi = n[2], other = n[3], total = sum(n),
            worst = (x = round(Int, w[1]), y = round(Int, w[2]), level = round(Int, w[3]), logtau = w[4], T = w[5], lnP = w[6], dist = w[7], du = w[8]),
            Y = (Y1, Y2))
end

eos_str(e) = e.total == 0 ? "none" :
    @sprintf("%d (ln P below %d, above %d; other %d; worst x %d y %d level %d ln axis %.2f T %.0f ln P %.3f, %.2g beyond the edge [%.3f, %.3f], δu %.3g)",
             e.total, e.lo, e.hi, e.other, e.worst.x, e.worst.y, e.worst.level, e.worst.logtau,
             e.worst.T, e.worst.lnP, e.worst.dist, e.Y..., e.worst.du)

"""
Stop qualification at the evaluated state of `pr` (HSEMHS-Scripts/design/CODEX_REVIEW_solver_time_round2_2026-10-28.md, finding 1):
an interval for the regularised Gauss–Newton decrement d = bᵀA⁻¹b / Φ, A = JᵀWJ + D, D = diag(ereg0) > 0, b = −JᵀWR.
For any approximate solution x with r = b − Ax, L = 2bᵀx − xᵀAx ≤ bᵀA⁻¹b ≤ U = L + rᵀD⁻¹r (the missing term is
rᵀA⁻¹r and A ⪰ D). This bounds the regularised metric (H + D, not H alone), not heights or global optimality.
PCG (undamped, mlm = 0) to `tol`; with `refine`, the tolerance is cut ×10 from the current x until the interval decides
`gn_tol` or `maxit` CG recurrence iterations in all are spent. `outcome`:
:qualified (U (1 + margin) < gn_tol), :not_stationary (L (1 − margin) > gn_tol), :undecided (the interval straddles
gn_tol within the budget) or :invalid (Φ, ereg0 or b not finite and positive; a non-finite or inconsistent interval,
e.g. a negative-curvature breakdown). b = 0 qualifies exactly (L = U = 0). Returns a NamedTuple with the outcome,
`lower`, `upper` (/ Φ), `pred` = bᵀx/Φ, `model` = (2bᵀx − ‖Jx‖²_W)/Φ, `ereg` = xᵀDx/Φ, `its`, `true_rel` = ‖r‖/‖b‖,
`grad_norm` = ‖b‖, `gn_tol`, `qual_tol`, the `step` and `phi` at which it was evaluated, and its work: `aprod` and
`minv` (operator and preconditioner applications, restarts and interval residuals included) and `seconds`. Uses `rhs` and `δ` as work
arrays and leaves pr.ereg = ereg0, pr.mlm = 0. `precond` (default :block) is the preconditioner of the qualification
solve, whatever the outer steps use (pr.prec is restored on return): the column blocks where the grid has them
(`blocks_ok`), the Fourier preconditioner otherwise (`precond` in the result says which), so that the interval is
computed the same way for every outer preconditioner.
"""
function qualify_stop(pr::TP, par, rhs, δ, ereg0, Φ; precond = :block, kw...)
    p0 = pr.prec
    pr.prec = precond == :block && blocks_ok(pr) ? :block : :fourier
    try
        return qualify_interval(pr, par, rhs, δ, ereg0, Φ; kw...)
    finally
        pr.prec = p0
    end
end

"""Column blocks need distinct x and y neighbours (as tp_setup)."""
blocks_ok(pr::TP) = pr.par.NX >= 3 && pr.ny >= 3      # (:full too: its qualification decides with ~1/6 the CG)

function qualify_interval(pr::TP, par, rhs, δ, ereg0, Φ; tol = 1e-2, maxit = 400, gn_tol = 1e-3, refine = true,
                          margin = 1e-6, step = 0)
    t0 = time(); cnt = zeros(Int, 2); fl = Ref(:none)
    pr.ereg = copy(ereg0); pr.mlm = 0.0
    wgrad!(pr, rhs); rhs .*= -1
    nb = gnorm(par, rhs)
    q(o, l, u, p, m, e, its, tr) = (outcome = o, lower = l, upper = u, pred = p, model = m, ereg = e, its = its,
                                    true_rel = tr, grad_norm = nb, gn_tol = gn_tol, qual_tol = tol, step = step, phi = Φ,
                                    aprod = cnt[1], minv = cnt[2], seconds = time() - t0, pcg = fl[], precond = pr.prec)
    (isfinite(Φ) && Φ > 0 && all(isfinite, ereg0) && all(>(0), ereg0) && isfinite(nb)) ||
        return q(:invalid, NaN, NaN, NaN, NaN, NaN, 0, NaN)
    fill!(δ, 0.0)
    nb == 0 && return q(:qualified, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0)
    setprec!(pr)
    t = similar(δ); its = 0; tol_k = tol
    while true
        k, _ = pcg!(Aop!, Minv!, par, pr, δ, rhs; tol = tol_k, maxit = maxit - its, x0 = its > 0, cnt = cnt, flag = fl)
        its += k
        abn = fl[] in PCG_ABNORMAL
        Aop!(pr, t, δ); cnt[1] += 1
        bx = gdot(par, δ, rhs); xAx = gdot(par, δ, t)
        rD = gsum(par, sum((rhs .- t) .^ 2 ./ ereg0)); tr = gnorm(par, rhs .- t) / nb
        e = gsum(par, sum(δ .^ 2 .* ereg0))
        L = 2bx - xAx; U = L + rD
        lo = L / Φ; up = U / Φ
        vals = (lo, up, bx / Φ, (2bx - (xAx - e)) / Φ, e / Φ, its, tr)
        all(isfinite, (L, U, xAx)) && L >= 0 && xAx >= 0 || return q(:invalid, vals...)
        up * (1 + margin) < gn_tol && return q(:qualified, vals...)
        lo * (1 - margin) > gn_tol && return q(:not_stationary, vals...)
        (refine && its < maxit && tol_k > 1e-12 && !abn) || return q(:undecided, vals...)   # no refining after a breakdown
        tol_k /= 10
    end
end

"""bup: global p1/p50/p99 of ln(β_f/β₀_f) and of w_f over the faces with finite β (diagnostics, logged per step)."""
function beta_stats(pr::TP)
    a = Float64[]; w = Float64[]
    @inbounds for i in 1:pr.nx, j in 1:pr.ny, f in 1:pr.n1-1
        β = pr.beta[f, j, i]; β0 = pr.beta0[f, j, i]
        isfinite(β) && isfinite(β0) || continue
        push!(a, log(β / β0)); push!(w, pr.mal[f, j, i])
    end
    qs = [0.01, 0.5, 0.99]
    return gquantiles(pr.par, a, qs)..., gquantiles(pr.par, w, qs)...
end

"""
bup, at the evaluated state (global): Φ with the maps of its own β (the solve's Φ) and with those of the start β₀ (pr is
left as evaluated); the fraction of faces whose w is below its start value and the median ln β/β₀ on them; the median
ln β/β₀ on the faces with β₀ < β* and with β₀ ≥ β*. Φ(β₀) ≫ Φ(β) would mean the decrease came from lowering w rather than
from the balance; since B is fixed, ln β/β₀ = Δ ln P̄_f (geometric face mean), so w fell exactly where P fell.
"""
function beta_check(pr::TP)
    Φe = phi(pr); b = copy(pr.beta)
    pr.beta .= pr.beta0; model_maps!(pr); Φs = phi(pr)
    pr.beta .= b; model_maps!(pr)
    dn = Float64[]; lo = Float64[]; hi = Float64[]; nf = 0; aβ = pr.mpar[3]
    @inbounds for i in 1:pr.nx, j in 1:pr.ny, f in 1:pr.n1-1
        β = b[f, j, i]; β0 = pr.beta0[f, j, i]
        isfinite(β) && isfinite(β0) || continue
        nf += 1; d = log(β / β0)
        β < β0 && push!(dn, d)
        push!(β0 < aβ ? lo : hi, d)
    end
    n = gsum(pr.par, Float64[nf, length(dn)])
    md = gquantiles(pr.par, [dn, lo, hi], 0.5)
    return (phi_end_beta = Φe, phi_start_beta = Φs, frac_w_down = n[2] / max(n[1], 1.0), dlnb_w_down = md[1], dlnb_low = md[2],
            dlnb_high = md[3])
end

"""Reused weights (`solve_tau` keyword): lengths n1, n1 − 1, n1, all finite and positive, and the cut level and grid
of the solve that made them when recorded (info.weights carries kc, n1, NX, ny). Face models (`sf` = this rank's (n1, ny,
nx) size): the weights must carry the frozen face scales `sf` of that size, finite and positive on the faces (part of Φ);
legacy weights must not. `field` (suppressed, anisotropic): also the frozen b_f (`bfx`, `bfy`, `bfz`, finite) and β_f
(`beta`, > 0, Inf allowed) of that size, made with the same `beta_update` (`bup`: :consistent; weights without the key
are :frozen). `rel` = (R = factors, par = [log10 τ_c, p, R_min]) of this solve's reliability (nothing: none): the weights
must carry the same `rel_par` and `rel`, and none without it."""
function check_weights(w, n1, kc, NX, ny, sf = nothing; field = false, bup = false, rel = nothing)
    rp = hasproperty(w, :rel_par) ? w.rel_par : nothing
    rel === nothing && rp !== nothing && error("solve_tau: weights were made with reliability = logistic $rp; this solve has none")
    if rel !== nothing
        rp === nothing && error("solve_tau: weights were made without the reliability; this solve has reliability = logistic $(rel.par)")
        rp == rel.par || error("solve_tau: weights were made with reliability $rp, this solve has $(rel.par)")
        hasproperty(w, :rel) && w.rel == rel.R || error("solve_tau: the weights' reliability factors differ from this solve's (axis or cut)")
    end
    if field
        wb = hasproperty(w, :beta_update) ? w.beta_update : :frozen; sb = bup ? :consistent : :frozen
        wb == sb || error("solve_tau: weights were made with beta_update = :$wb, this solve has :$sb")
        for k in (:bfx, :bfy, :bfz, :beta)
            hasproperty(w, k) || error("solve_tau: this balance model needs the face field data $k with the weights (info.weights of such a solve)")
            size(getproperty(w, k)) == sf || error("solve_tau: face field data $k have size $(size(getproperty(w, k))), expected $sf")
        end
        all(isfinite, w.bfx) && all(isfinite, w.bfy) && all(isfinite, w.bfz) || error("solve_tau: face field directions must be finite")
        all(>(0), w.beta) && !any(isnan, w.beta) || error("solve_tau: face β must be > 0")
    end
    if sf === nothing
        hasproperty(w, :sf) && error("solve_tau: weights carry face scales sf (balance_model = :full); this solve is :legacy")
    else
        hasproperty(w, :sf) || error("solve_tau: balance_model = :full needs the face scales sf with the weights (info.weights of a :full solve)")
        size(w.sf) == sf || error("solve_tau: face scales sf have size $(size(w.sf)), expected $sf")
        all(v -> isfinite(v) && v > 0, @view w.sf[1:n1-1, :, :]) || error("solve_tau: face scales sf must be finite and positive")
    end
    length(w.wc) == n1 && length(w.wf) == n1 - 1 && length(w.ereg) == n1 ||
        error("solve_tau: weights have lengths $((length(w.wc), length(w.wf), length(w.ereg))), expected $((n1, n1 - 1, n1))")
    all(v -> all(isfinite, v) && all(>(0), v), (w.wc, w.wf, w.ereg)) || error("solve_tau: weights must be finite and positive")
    for (k, v) in ((:kc, kc), (:n1, n1), (:NX, NX), (:ny, ny))
        hasproperty(w, k) && getproperty(w, k) != v && error("solve_tau: weights were made with $k = $(getproperty(w, k)), this solve has $v")
    end
    return nothing
end

"""
`height_reference = :auto` (the default of the drivers and the embedded API): :tau1 for a run without a cut, the cut at
the top level allowed (k_c ≤ 2: only the top level fixed), where the cut height is the top of the atmosphere, far from
the observed layers, and a restart moves z(τ = 1) with it; :cut otherwise (bit-identical to before). :cut and :tau1 as given.
"""
resolve_reference(hr::Symbol, kc::Integer) = hr == :auto ? (kc <= 2 ? :tau1 : :cut) : hr

"""Whether the stop file `path` exists ("" = none): rank 0 tests it (access(2), no allocation), every rank gets the answer."""
stop_requested(par, path::AbstractString) =
    !isempty(path) && gcount(par, rank0(par) && ccall(:access, Cint, (Cstring, Cint), path, 0) == 0 ? 1 : 0) > 0

"""
    solve_tau(par, tab, g, lt, lT, Bx, By, Bz, u, z0, dx, dy; logtau_cut, max_steps, rtol, n_consec, cg_maxit,
              dc_cap, lm_mu0, logf, mu, slant)

Direct Poisson solve from the column HSE in τ (u = ln P, z0 aligned and gauged). Stops on the objective only: when the
relative decrease (Φ_prev − Φ)/Φ_prev of accepted steps is below rtol on n_consec consecutive steps (a single small
step is not enough: Φ is nearly flat along the heights of a few strong-field columns). Height changes are logged, not
used for stopping.
Returns (u, z, Φ0, Φ, steps, kc, info). `info` (a NamedTuple) carries the stopping `reason` (:converged, :no_descent,
:domain_limited (no decrease, and the last step had no feasible fraction: `feas_scale`), :max_steps, :eos_out_of_envelope for a start state outside the table, in which case u and z are the inputs), the
Gauss–Newton decrement `gn_decrement` (the relative decrease of Φ a further undamped Gauss–Newton step would predict:
a scale-free stationarity measure), the gradient norm `grad_norm` = ‖Jᵀ W R‖, the last linear solve (`cg_its`,
`cg_rel`), the final damping `lm_mu`, `rms0`/`rms` = √(Φ/W) and `phi0_zero`. `S` reuses a cached SlabFFT for these
grid sizes; `info.work`: step solves (CG recurrence iterations `cg`, linear solves with retries `solves`, operator and
preconditioner applications `aprod`, `minv`; the ‖Jδ‖² product per solve is not counted), `evals` (trial and start
evaluations of R), `restores` (re-evaluations of the linearisation state after a failed try), qualification
(`qual_cg`, `qual_aprod`, `qual_minv`), the final stationarity diagnostic (`final_*`, zero when it reuses the stop
check at the returned state) and seconds (`step_s`, `qual_s`, `final_s`, `total_s`); `rms_atol` > 0 accepts a start state with √(Φ₀/W) ≤ rms_atol as converged in zero steps. `mu` = cos θ
(lt is τ along the line of sight) and `slant` = (t_x, t_y) of the inclined geometry ((0, 0): vertical columns). `mass`: lt
is log10 m along the line of sight, `logtau_cut` the cut on it; z0 is gauged by the caller (`gauge!` with `logtau_mass`).
`on_step(s, u, z, info)` (diagnostics) is called after every accepted step with the state (z not yet gauged) and
`info = (phi, pred, cg_its, cg_rel, alpha, seconds)`; `pred` is the step's predicted relative decrease δ·(−JᵀWR)/Φ.
`stop = :gn` (HSEMHS-Scripts/design/tau/SOLVER_TIME_DESIGN.md D1) stops instead when `pred` < gn_tol on gn_consec consecutive
accepted steps: no Gauss–Newton step could lower Φ by more than that fraction (scale-free; independent of the tail).
`balance` (inclined geometry only): :vertical (default, D0) or :ray (the column residual along the ray).
D2 (HSEMHS-Scripts/design/tau/SOLVER_TIME_DESIGN.md): `lm = :gain` sets the damping from the gain ratio ρ = actual / model decrease of
the accepted step (model 2α g·δ − α²‖Jδ‖²_W, g = −JᵀWR): ρ > 0.75 lowers μ ×3, ρ < 0.25 raises it to max(4μ, 1);
`lm = :alpha` is the earlier rule (from the line-search length); `lm = :fixed` keeps μ = lm_mu0 (raised only when no
step decreases Φ; with `damping = :marquardt` and `cap_frac = 0`: fixed Marquardt damping, no cap retries). `forcing = :ew` sets the CG tolerance from the outer
progress, η = clamp(pred of the previous step, eta_min, eta_max), with at most `cg_cap` iterations; `forcing = :fixed`
uses cg_tol and cg_maxit. `precond` (D3b): :fourier (layer-median Fourier modes), :block (exact column blocks, block
Jacobi; `colblocks!`), :hybrid (both, the Fourier part on the modes |k| ≤ `klow` (mode index) only; D3c) or :switch
(:fourier until the first step whose CG ends at its iteration limit without reaching its tolerance, :block from the
next solve on, for the rest of the solve; the Fourier solves' truncation keeps the early, large steps within the caps,
the column blocks resolve the late ones; design §6.14, `work.switch_step`).
`damping = :marquardt` (block preconditioners only) damps with μ diag(JᵀWJ) instead of μ times the regularisation
shape, from `mlm_min` up, and treats a step the caps would scale below `cap_frac` as outside the trust region (μ is
raised and the step solved again): the column blocks expose near-null directions (ln P just below the cut) that the
undamped step fills with huge values. A failed line search re-evaluates the state before the next solve.
`stop = :gn` with `qualify` (default): when pred < gn_tol on gn_consec steps, `qualify_stop` bounds the undamped
regularised decrement at the current state (PCG from `qual_tol`, refined, at most `qual_maxit` products): converged if
the upper bound is below gn_tol; the run continues if the lower bound is above; reason :unresolved if the interval
still straddles gn_tol or is invalid (`info.stop_check`: the outcome, bounds, step and work of the last check; at the
returned state it also supplies the stationarity diagnostics instead of a second, weaker solve).
Round-off (`phi_floor`): a start state whose Φ is at or below the round-off floor of its own residual terms returns at
once with :converged (info.roundoff = :start); a step that finds no decrease from such a state ends :converged
(info.roundoff = :no_descent) instead of :no_descent. A step that finds no decrease from a state above the floor ends
:no_descent (or :domain_limited) as before; the gn_tol decrement test and the step budget are unchanged.
`weights` = (wc, wf, ereg) replaces the weights and regularisation computed from the start state (the objective of
another solve of the same cube, so that different starts minimise the same Φ; checked by `check_weights`);
`info.weights` returns those used, with the cut level and grid. `feas` (default true): each trial starts at no more
than 0.99 of the fraction of δ that keeps every solved ln P inside the table less FEAS_MARGIN (`feas_scale`; the steps
it limited are counted in `info.work.feas_limited`); failed trials log their out-of-table cells (`eos_cells`).
Diagnostics (not for production): `lnp_bound` > 0 projects every trial onto |ln P − ln P_start| ≤ lnp_bound on the solved
levels (the line search still needs a decrease of Φ); `cut_dlnp` adds a constant to ln P of the start on the cut level
and below, i.e. multiplies the fixed cut pressure by e^cut_dlnp.
`height_reference = :auto` resolves to :tau1 without a cut (k_c ≤ 2), else :cut (`resolve_reference`; logged).
`given_anchor` (a given start, e.g. a start file): with :tau1 slot 1 starts at z0 of the reference level itself, so
z(τ = 1) of the start is the given one, instead of z integrated from z0 at the cut with u (which, for a file solved with
a lower cut, moves z(τ = 1) by the difference of the file's heights above its cut from that integral).
`height_reference = :tau1`: the height unknown of each column (slot 1, which ereg[1], dc_cap and the preconditioners act on)
is z at the level nearest log10 τ = 0 (mass axis: log10 m = 1.5, as the logged z quantiles) instead of at the cut, the
heights built down and up from it (`href`); levels above the cut still move with the cut level. A relabelling of the
unknowns: same Φ and minimisers, another solver path. A reference level at or above the cut is the cut (:cut). Φ does
not see a column shift in the Nyquist mode of an even grid dimension (centred differences); ereg[1] holds it at its start
value of the slot-1 level, so the two references can end apart by such a shift.
`balance_model = :full`: Φ = Σ_f wf |r̃_f|², the 3-vector balance on the faces (module header), s_f frozen at the start
(`face_scales!`) and returned with the weights (`info.weights.sf`, required by and checked with `weights`). Vertical
columns (slant (0, 0)) and horiz_weight = 1 only; every `precond` (column blocks of the face rows, `colblocks!`; :fourier
recommended for the steps, module header), the stop qualification and the final stationarity solve on the column blocks
as legacy; RMS = √(Φ/W) with W = 3 Σ wf per column. `:suppressed` (`suppress_beta_star`) and `:anisotropic`
(`aniso_p`, `aniso_beta_star`, `aniso_eps`): the model rows of each face (`model_maps!`, module header) with b_f, β_f
frozen at the start (`face_fields!`) and returned with the weights (`bfx`, `bfy`, `bfz`, `beta`; required by `weights`,
which then give the maps with this solve's parameters); the same limits and W. `beta_update = :consistent` (hybrid only,
module header): β_f from the current ln P at every evaluation, its derivative in the Jacobian; `info.weights.beta` is β₀
of the start (geometric face mean), `beta_end` β at the returned state and `beta_update = :consistent`; reused weights
must have been made with the same beta_update (b_f from them, β again from the current ln P); `info.beta_check` (else
nothing) compares Φ at the returned state with β frozen there and at the start (`beta_check`).
`reliability = :logistic` (hybrid only, τ axis; module header): the rows of face f × R_f of the axis
(`reliability_logtau_c`, `reliability_p`, `reliability_min`), constant data: wf R² in every operator, the RMS
normaliser W = 3 Σ wf R² per column; `info.weights` keeps wf without R and carries `rel` (R) and `rel_par`; reused weights
must have the same settings. The start logs R² at a few faces.
`checkpoint` = (every = N, stop = path, write = f): after every N-th accepted step (N = 0: never) and after an accepted
step that finds the file `stop` ("" = none; rank 0 tests it, the answer is global) the collective call
f(state) receives the state to resume from (module header): (step, phi, phi0, lm_mu, nsmall, npred, cg_tol, switch_step,
kref, c, zrel, weights = info.weights so far, u, z = the heights, not gauged, reason = :checkpoint | :user_stop, seconds);
its arrays are the solver's own (copy to keep them). With the stop file the solve then ends with reason :user_stop
(no final stationarity solve). The write and the test come after the stop rules: a step that converges writes nothing.
`resume` = such a state (u the start ln P as in it, z0 any heights of the same size): its weights in place of `weights`,
its layer scales, zrel, c and kref (which must be this solve's), μ, the stop counts, the forcing tolerance (forcing =
:ew) and the :switch state; Φ₀ is the original start's, steps continue from `step` (max_steps counts all of them) and
the start round-off test, cut_dlnp (already in u) and lnp_bound (refused) do not apply. Φ at the resumed state must be
the checkpoint's to 1e-10 (InvalidInput otherwise: another cube or setting); `info.work` counts the resumed part only.
"""
function solve_tau(par, tab, g, lt, lT, Bx, By, Bz, u, z0, dx, dy; logtau_cut = -4.0, max_steps = 60, rtol = 1e-4,
                   n_consec = 3, cg_maxit = 80,
                   cg_tol = 1e-3, dc_cap = 3e5, du_cap = 2.0, lm_mu0 = 0.0, logf = s -> nothing, S = nothing,
                   rms_atol = 0.0, stationarity = true, mu = 1.0, slant = (0.0, 0.0), on_step = nothing,
                   stop = :phi, gn_tol = 1e-3, gn_consec = 2, balance = :vertical, lm = :alpha, forcing = :fixed,
                   cg_cap = 200, eta_min = 0.005, eta_max = 0.1, precond = :fourier, klow = 8,
                   damping = :reg, cap_frac = 0.5, mlm_min = 0.01, weights = nothing, qualify = true, qual_tol = 1e-2,
                   qual_maxit = 400, feas = true, mass = false, horiz_weight = 1.0, lnp_bound = 0.0, cut_dlnp = 0.0,
                   layer_scales = nothing, height_reference = :cut, balance_model = :legacy, suppress_beta_star = 0.5,
                   aniso_p = 0.62, aniso_beta_star = 0.135, aniso_eps = 0.0, beta_update = :frozen, checkpoint = nothing,
                   resume = nothing, given_anchor = false, reliability = :none, reliability_logtau_c = -5.5,
                   reliability_p = 3.0, reliability_min = 1e-6, vertical_quadrature = :trapezoid,
                   horizontal_derivative = :tau_surface, step_control = :cap)
    nt, ny, nx = size(lT); NX = par.NX
    balance_model in BALANCE_MODELS || H.invalid("solve_tau: balance_model must be one of $BALANCE_MODELS, got :$balance_model")
    beta_errors(balance_model, aniso_eps, beta_update)
    reliability_errors(balance_model, aniso_eps, reliability, mass, reliability_logtau_c, reliability_p, reliability_min)
    if balance_model != :legacy                      # first version of the face models: vertical columns, Φ's own weights
        slant == (0.0, 0.0) || H.invalid("solve_tau: balance_model = :$balance_model is not implemented for the inclined geometry")
        horiz_weight == 1 || H.invalid("solve_tau: balance_model = :$balance_model is not implemented with horiz_weight ≠ 1")
    end
    height_reference in (:auto, :cut, :tau1) || error("solve_tau: height_reference must be :auto, :cut or :tau1, got :$height_reference")
    sw = precond == :switch; nsw = 0                 # nsw: the step after which :switch changed to column blocks
    vq0 = vertical_quadrature; hd0 = horizontal_derivative; kc0 = argmin(abs.(lt .- logtau_cut))   # the cut level of tp_setup
    vertical_quadrature = resolve_operator(vq0, :simpson4, :trapezoid, kc0, mass, slant)
    horizontal_derivative = resolve_operator(hd0, :common_height, :tau_surface, kc0, mass, slant)
    pr, c = tp_setup(par, tab, g, lt, lT, Bx, By, Bz, z0, dx, dy; logtau_cut = logtau_cut, S = S, mu = mu, slant = slant,
                     balance = balance, precond = sw ? :block : precond, klow = klow, mass = mass, balance_model = balance_model,
                     suppress_beta_star = suppress_beta_star, aniso_p = aniso_p, aniso_beta_star = aniso_beta_star, aniso_eps = aniso_eps,
                     beta_update = beta_update, vertical_quadrature = vertical_quadrature, horizontal_derivative = horizontal_derivative)
    sw = sw && pr.prec == :block                     # tp_setup falls back to :fourier where blocks are not possible
    sw && (pr.prec = :fourier)
    kc, n1 = pr.kc, pr.n1
    hr0 = height_reference; height_reference = resolve_reference(height_reference, kc)
    logf("height reference: $height_reference" * (hr0 == :auto ? " (auto: $(height_reference == :tau1 ? "no cut" : "a cut"), cut level $kc)" : ""))
    (pr.sq || pr.ch || vq0 == :auto || hd0 == :auto) &&
        logf("operators: vertical_quadrature $vertical_quadrature$(vq0 == :auto ? " (auto)" : ""), horizontal_derivative $horizontal_derivative$(hd0 == :auto ? " (auto)" : "")")
    olog() = pr.ch ? @sprintf(" | neighbour heights outside: %d above the top, %d below the bottom", pr.nout...) : ""
    if resume !== nothing                            # a checkpoint of this solve: its frozen data, start heights and step state
        weights === nothing || H.invalid("solve_tau: resume carries its own weights; do not pass weights too")
        lnp_bound > 0 && H.invalid("solve_tau: resume is not implemented with lnp_bound > 0 (the box of the original start)")
        size(resume.zrel) == size(pr.zrel) && size(resume.c) == size(c) ||
            H.invalid("solve_tau: checkpoint heights of sizes $(size(resume.zrel)), $(size(resume.c)); this solve has $(size(pr.zrel)), $(size(c))")
        pr.zrel .= resume.zrel; weights = resume.weights; layer_scales = (H = weights.H, dz = weights.dz)
    end
    WORK0 = (cg = 0, solves = 0, aprod = 0, minv = 0, evals = 1, restores = 0, qual_cg = 0, qual_aprod = 0, qual_minv = 0,
             final_cg = 0, final_aprod = 0, final_minv = 0, feas_limited = 0, cg_abnormal = 0, switch_step = 0, step_s = 0.0, qual_s = 0.0, final_s = 0.0, total_s = 0.0)
    tstart = time()
    damping == :marquardt && (pr.prec == :fourier || sw) && error("solve_tau: damping = :marquardt needs precond = :block or :hybrid")
    mq = damping == :marquardt
    sc0 = step_control; step_control = resolve_operator(sc0, :trust, :cap, kc0, mass, slant)
    step_control in (:cap, :trust) || H.invalid("step_control must be :auto, :cap or :trust, got :$sc0")
    trs = step_control == :trust; ntr = 0             # :trust: the caps' trust region raises μ D (damping = :reg) as :marquardt
    (trs || sc0 == :auto) && logf("step control: $step_control$(sc0 == :auto ? " (auto)" : "")")
    Z() = zeros(n1, ny, nx)
    cut_dlnp != 0 && resume === nothing && (@views u[kc:nt, :, :] .+= cut_dlnp)   # boundary sensitivity: the cut pressure (and the start below it) × e^cut_dlnp
    uref = lnp_bound > 0 ? u[kc+1:nt, :, :] : nothing       # diagnostic box: every solved ln P within ±lnp_bound of the start
    _, bad = evaluate!(pr, u, c)
    if bad > 0                                       # gcount inside evaluate!: every rank takes this branch
        info = (reason = :eos_out_of_envelope, gn_decrement = NaN, gn_decrement_source = :not_evaluated, grad_norm = NaN, cg_its = 0, cg_rel = NaN,
                lm_mu = lm_mu0, rms0 = NaN, rms = NaN, phi0_zero = false, weights = nothing, stop_check = nothing,
                work = WORK0, phi_floor = NaN, roundoff = :none, beta_check = nothing)
        return u, copy(z0), NaN, NaN, 0, kc, info
    end
    if height_reference == :tau1                     # unknown slot 1 = the height of the level nearest τ = 1 (same heights)
        pr.kref = max(argmin(abs.(lt .- (mass ? 1.5 : 0.0))), kc)   # a reference at or above the cut: the cut (legacy)
        c .= @view (given_anchor ? z0 : pr.z)[pr.kref, :, :]   # given_anchor: the start's own height there (a given start)
    end
    if resume !== nothing
        resume.kref == pr.kref || H.invalid("solve_tau: the checkpoint's height reference level is $(resume.kref), this solve's $(pr.kref)")
        c .= resume.c
    end
    Hb, dzf, Wtot = tp_weights!(pr, g, dx; scales = layer_scales)
    rl = reliability == :logistic                    # R_f of the axis (constant data), on the rows after the weights
    rel = rl ? (R = reliability_factors(lt, kc, n1, reliability_logtau_c, reliability_p, reliability_min),
                par = Float64[reliability_logtau_c, reliability_p, reliability_min]) : nothing
    fu = faces(pr); fu && face_scales!(pr)            # s_f = Δz_f of the start, frozen with the weights
    mm = withM(pr); mm && face_fields!(pr, u)        # b_f, β_f of the start, frozen too (bup: β_f follows u, β₀ kept)
    if weights !== nothing                           # the objective of another solve (same cube, grid and cut)
        check_weights(weights, n1, kc, NX, ny, fu ? size(pr.sf) : nothing; field = mm, bup = pr.bup, rel = rel)
        pr.wc = copy(weights.wc); pr.wf = copy(weights.wf); pr.ereg = copy(weights.ereg)
        fu && (pr.sf .= weights.sf)
        mm && (pr.bfx .= weights.bfx; pr.bfy .= weights.bfy; pr.bfz .= weights.bfz)
        mm && !pr.bup && (pr.beta .= weights.beta; model_maps!(pr))   # bup: β from u (weights.beta, β₀ of their solve, unused)
        resume !== nothing && pr.bup && (pr.beta0 .= weights.beta)    # resume: β₀ of the original start (diagnostics)
        Wtot = (2 * sum(pr.wc) + sum(pr.wf)) * ny * NX
    elseif horiz_weight != 1                         # sensitivity of the solution to the residual metric: ereg stays as computed
        pr.wc .*= horiz_weight
        Wtot = (2 * sum(pr.wc) + sum(pr.wf)) * ny * NX
    end
    wf0 = copy(pr.wf); er0 = copy(pr.ereg)            # info.weights: wf and ereg without the reliability
    if rl
        reliability!(pr, rel.R)
        logf(@sprintf("reliability: logistic, log10 τ_c %.2f, p %.3g, R_min %.1e; face log10 τ, R²: %s", rel.par..., reliability_table(lt, kc, rel.R)))
    end
    fu && (Wtot = 3 * sum(pr.wf) * ny * NX)          # :full: three components on every face (with the reliability: Σ wf R²)
    wts = (wc = copy(pr.wc), wf = wf0, ereg = er0, kc = kc, n1 = n1, NX = NX, ny = ny, H = copy(Hb), dz = copy(dzf))
    fu && (wts = merge(wts, (sf = copy(pr.sf),)))    # :full: the frozen face scales are part of Φ
    mm && (wts = merge(wts, (bfx = copy(pr.bfx), bfy = copy(pr.bfy), bfz = copy(pr.bfz), beta = copy(pr.beta))))
    pr.bup && (wts = merge(wts, (beta = copy(pr.beta0), beta_end = copy(pr.beta0), beta_update = :consistent)))
    rl && (wts = merge(wts, (rel = copy(rel.R), rel_par = copy(rel.par))))
    k0 = argmin(abs.(lt .- (mass ? 1.5 : 0.0)))              # a level near τ = 1 (mass axis: τ is not on it; log10 m ≈ 1.5)
    zlab = mass ? @sprintf("z(log m=%.2f)", lt[k0]) : "z(τ=1)"; axlab = mass ? "log10 m" : "log10 τ"
    zq() = gquantiles(par, pr.z[k0, :, :], [0.01, 0.5, 0.99]) ./ 1e3
    Φ, _ = evaluate!(pr, u, c); Φ0 = resume === nothing ? Φ : resume.phi0
    resume === nothing || abs(Φ - resume.phi) <= 1e-10 * abs(resume.phi) ||
        H.invalid(@sprintf("solve_tau: Φ at the resumed state is %.15e, the checkpoint's %.15e: not this cube or objective", Φ, resume.phi))
    logf(@sprintf("start: cut at %s = %.2f (level %d, %d ln P levels + 1 height per column at level %d), Φ %.6e, RMS %.4e | %s | %s p1/p50/p99 %.1f / %.1f / %.1f km",
                  axlab, lt[kc], kc, n1 - 1, pr.kref, Φ, sqrt(Φ / Wtot), bands(pr, lt, Hb, dzf), zlab, zq()...) * olog())
    blog(s) = pr.bup && logf(@sprintf("%s: ln β/β₀ p1/p50/p99 %.3g / %.3g / %.3g | w p1/p50/p99 %.3g / %.3g / %.3g", s, beta_stats(pr)...))
    blog("start (beta_update = consistent)")
    resume === nothing || logf(@sprintf("resume after step %d: Φ/Φ₀ %.6e (checkpoint %.6e), μ %.3g", resume.step, Φ / Φ0, resume.phi / Φ0, resume.lm_mu))
    reason = :max_steps
    Φfl = phi_floor(pr, u)
    if resume === nothing && (sqrt(Φ0 / Wtot) <= rms_atol || Φ0 == 0 || Φ0 <= Φfl)
        info = (reason = :converged, gn_decrement = 0.0, gn_decrement_source = :not_evaluated, grad_norm = 0.0, cg_its = 0, cg_rel = 0.0, lm_mu = lm_mu0,
                rms0 = sqrt(Φ0 / Wtot), rms = sqrt(Φ0 / Wtot), phi0_zero = Φ0 == 0, weights = wts, stop_check = nothing,
                work = merge(WORK0, (evals = 2, total_s = time() - tstart)), phi_floor = Φfl,
                roundoff = Φ0 <= Φfl ? :start : :none, beta_check = nothing)
        logf(Φ0 <= Φfl ? @sprintf("start state at round-off (Φ %.3e ≤ floor %.3e): no steps", Φ0, Φfl) :
                         "start state already within rms_atol: no steps")
        return u, copy(pr.z), Φ0, Φ0, 0, kc, info
    end
    rnd = :none
    # Levenberg–Marquardt: damping μ D (D the regularisation's diagonal shape), raised ×4 when a step fails, lowered ×3
    # after a full step; steps over the caps are scaled as a whole (an element-wise clamp can make an ascent direction)
    δ = Z(); rhs = Z(); ut = copy(u); ct = copy(c)
    ereg0 = copy(pr.ereg); Dlm = ereg0 ./ 1e-2
    μ = lm_mu0; steps = 0; nsmall = 0; npred = 0; qinfo = nothing
    # work: CG recurrence iterations, linear solves (retries included), operator / preconditioner applications, trial
    # evaluations (start evaluations included), restorations of the linearisation state, qualification, seconds
    ncg = 0; nsolve = 0; neval = 2; nrest = 0; nqual = 0; cstep = zeros(Int, 2); cqual = zeros(Int, 2)
    tsteps = 0.0; tqual = 0.0; nfeas = 0; nabn = 0; pfl = Ref(:none)              # nfeas: tries whose start α the EOS boundary limited
    η = eta_max; tol_k, maxit_k = forcing == :ew ? (η, cg_cap) : (cg_tol, cg_maxit)
    if resume !== nothing                            # the step state of the checkpoint
        μ = resume.lm_mu; steps = resume.step; nsmall = resume.nsmall; npred = resume.npred
        forcing == :ew && (tol_k = resume.cg_tol)
        sw && resume.switch_step > 0 && (nsw = resume.switch_step; pr.prec = :block)
    end
    jx, jy, jz = Z(), Z(), Z()
    for s in steps+1:max_steps
        t0 = time(); gcn = Base.gc_num()                 # the step's allocations and GC time, logged
        wgrad!(pr, rhs); rhs .*= -1
        accepted = false; its = 0; rel = 0.0; α = 1.0; Φt = Inf; sc = 1.0; pred = NaN; jj = NaN
        cg_s = 0; tries_s = 0; ev_s = 0
        fails = String[]; αf = Inf                        # per failed try: μ, CG, pred, cap scale, trial Φ/Φ (bad = EOS out of range)
        for tries in 1:8
            tries_s = tries
            if mq
                pr.mlm = μ
            else
                pr.ereg = ereg0 .+ μ .* Dlm
            end
            setprec!(pr)
            its, rel = pcg!(Aop!, Minv!, par, pr, δ, rhs; tol = tol_k, maxit = maxit_k, cnt = cstep, flag = pfl)
            pfl[] in PCG_ABNORMAL && (nabn += 1; logf(@sprintf("step %2d: PCG ended %s after %d its (true rel %.2e)", s, pfl[], its, rel)))
            cg_s += its
            pred = gdot(par, δ, rhs) / Φ
            Jbal!(pr, jx, jy, jz, δ)                  # ‖Jδ‖²_W at the linearisation state (before the line search)
            jj = wnorm2(pr, jx, jy, jz)
            mu_ = gmax(par, maximum(abs, @view δ[2:end, :, :])); mc = gmax(par, maximum(abs, @view δ[1, :, :]))
            sc = min(1.0, du_cap / mu_, dc_cap / mc)
            if (mq || trs) && sc < cap_frac && tries < 8  # the step leaves the trust region set by the caps: damp more
                μ = max(4μ, mq ? mlm_min : 1.0)
                ntr += 1
                continue
            end
            αf = feas ? feas_scale(pr, u, δ) : Inf          # fraction to the EOS-table boundary (ln P)
            α = min(sc, 0.99αf); trial = String[]; αf < sc / 0.99 && (nfeas += 1)
            for ls in 1:12                                # 4 halvings, more while the trial leaves the EOS table
                ls > 4 && bad == 0 && break
                ut .= u; @views ut[kc+1:nt, :, :] .+= α .* δ[2:end, :, :]
                uref === nothing || (@views ut[kc+1:nt, :, :] .= clamp.(ut[kc+1:nt, :, :], uref .- lnp_bound, uref .+ lnp_bound))
                @views ct .= c .+ α .* δ[1, :, :]
                Φt, bad = evaluate!(pr, ut, ct); ev_s += 1
                bad == 0 && Φt < Φ && (accepted = true; break)
                push!(trial, bad == 0 ? @sprintf("%.4g", Φt / Φ) : "bad " * eos_str(eos_cells(pr, ut; δ = δ)))
                α /= 2
            end
            accepted && break
            nrest += 1
            push!(fails, @sprintf("μ %.3g: CG %d rel %.2g pred %.3g cap %.3g feasible %.3g, Φ/Φ [%s]", μ, its, rel, pred, sc, αf,
                                  join(trial, " | ")))
            evaluate!(pr, u, c)                           # back to the linearisation state before solving again
            μ = max(4μ, mq ? mlm_min : 1.0)
        end
        ncg += cg_s; nsolve += tries_s; neval += ev_s
        if !accepted
            evaluate!(pr, u, c); nrest += 1
            Φfl = phi_floor(pr, u)
            if Φ <= Φfl                                   # no decrease because the state is a discrete equilibrium to round-off
                logf(@sprintf("step %2d: no decrease, and Φ %.3e is at the round-off floor %.3e: converged (round-off)", s, Φ, Φfl))
                reason = :converged; rnd = :no_descent
                break
            end
            dom = αf == 0
            logf(@sprintf("step %2d: no decrease up to μ = %.3g%s; stopping", s, μ,
                          dom ? " (the last step had no feasible fraction: a solved ln P at the EOS-domain bound it moves toward)" : ""))
            foreach(f -> logf("    failed try " * f), fails)
            reason = dom ? :domain_limited : :no_descent
            break
        end
        dec = (Φ - Φt) / Φ
        model = 2α * pred - α^2 * jj / Φ             # relative model decrease of the step αδ
        ρg = dec / model
        if lm == :fixed                              # constant damping (raised only by a failed line search above)
        elseif lm == :gain
            μ = !(model > 0) || ρg < 0.25 ? max(4μ, mq ? mlm_min : 1.0) : ρg > 0.75 ? μ / 3 : μ
        else
            μ = α == 1.0 ? μ / 3 : (α >= sc / 2 ? μ : 2μ)
        end
        μ < (mq ? mlm_min / 10 : 1e-3) && (μ = 0.0)
        u .= ut; c .= ct; Φ = Φt; steps = s
        dzmax = α * gmax(par, maximum(abs, @view δ[1, :, :]))
        nsmall = dec < rtol ? nsmall + 1 : 0
        logf(@sprintf("step %2d: Φ/Φ₀ %.3e (ΔΦ/Φ %.2e, predicted %.2e, model %.2e, ρ %.2f), RMS %.4e | CG %d its (rel %.1e, tol %.1e; step %d its in %d solves, %d evaluations), α %.3g (cap scale %.3g, feasible %.3g), μ next %.3g, max|δc| %.1f km | %s p1/p50/p99 %.1f / %.1f / %.1f km | %.1f s",
                      s, Φ / Φ0, dec, pred, model, ρg, sqrt(Φ / Wtot), its, rel, tol_k, cg_s, tries_s, ev_s, α, sc, αf, μ, dzmax / 1e3, zlab, zq()..., time() - t0) *
             @sprintf(" (alloc %.1f MB, gc %.2f s)", Base.GC_Diff(Base.gc_num(), gcn).allocd / 2^20, Base.GC_Diff(Base.gc_num(), gcn).total_time / 1e9) *
             olog())
        tsteps += time() - t0
        blog(@sprintf("step %2d", s))
        if sw && nsw == 0 && pr.prec == :fourier && pfl[] == :maxit       # the Fourier solve stopped at its limit
            nsw = s; pr.prec = :block
            logf(@sprintf("step %2d: CG reached its limit (%d its, rel %.1e): column blocks from step %d on", s, its, rel, s + 1))
        end
        φh, φv, φt = on_step === nothing ? (NaN, NaN, NaN) : phi_parts(pr)
        on_step === nothing || on_step(s, u, pr.z, (phi = Φ, pred = pred, cg_its = its, cg_rel = rel, alpha = α,
                                                    seconds = time() - t0, model = model, rho = ρg, cg_tol = tol_k, lm_mu = μ,
                                                    cg_step = cg_s, solves = tries_s, evals = ev_s, cap_scale = sc,
                                                    feas_scale = αf, phi_h = φh, phi_v = φv, phi_v3 = φt))
        forcing == :ew && isfinite(pred) && (tol_k = clamp(pred, eta_min, eta_max))
        npred = pred < gn_tol ? npred + 1 : 0
        if stop == :gn
            if npred >= gn_consec
                qualify || (logf(@sprintf("converged: predicted decrease < %.0e on %d consecutive steps (last max|δc| %.1f m)",
                                          gn_tol, npred, dzmax)); reason = :converged; break)
                # the steps' pred is that of the damped, inexactly solved system at the previous state: qualify at this
                # state with an interval for the undamped regularised decrement (qualify_stop)
                q = qualify_stop(pr, par, rhs, δ, ereg0, Φ; tol = qual_tol, maxit = qual_maxit, gn_tol = gn_tol, step = s)
                qinfo = q; nqual += q.its; cqual[1] += q.aprod; cqual[2] += q.minv; tqual += q.seconds
                logf(@sprintf("stop check (step %d): %s, regularised decrement in [%.2e, %.2e] (tol %.0e) | pred %.2e, model %.2e, ereg part %.2e | CG %d its, true rel %.1e",
                              s, q.outcome, q.lower, q.upper, gn_tol, q.pred, q.model, q.ereg, q.its, q.true_rel))
                if q.outcome == :qualified
                    logf(@sprintf("converged: decrement < %.0e qualified (last max|δc| %.1f m)", gn_tol, dzmax))
                    reason = :converged; break
                elseif q.outcome == :not_stationary
                    npred = 0                                    # the decrement is above the threshold: carry on
                else
                    logf("stop unresolved: the qualification did not decide the threshold within its budget; stopping")
                    reason = :unresolved; break
                end
            end
        else
            nsmall >= n_consec && (logf(@sprintf("converged: ΔΦ/Φ < %.0e on %d consecutive steps (last max|δc| %.1f m)", rtol, nsmall, dzmax));
                                   reason = :converged; break)
        end
        if checkpoint !== nothing                    # every step: the stop-file test; the state goes out every N steps only
            halt = stop_requested(par, checkpoint.stop)
            if halt || (checkpoint.every > 0 && s % checkpoint.every == 0)
                checkpoint.write((step = s, phi = Φ, phi0 = Φ0, lm_mu = μ, nsmall = nsmall, npred = npred, cg_tol = tol_k,
                                  switch_step = nsw, kref = pr.kref, c = c, zrel = pr.zrel, weights = wts, u = u, z = pr.z,
                                  reason = halt ? :user_stop : :checkpoint, seconds = time() - tstart))
            end
            halt && (logf(@sprintf("step %2d: stop file %s found: stopping", s, checkpoint.stop)); reason = :user_stop; break)
        end
    end
    pr.ereg = ereg0; pr.mlm = 0.0
    logf("end: " * bands(pr, lt, Hb, dzf) * olog())
    bchk = nothing
    if pr.bup                                        # the weights at the end against those of the start, at the returned state
        wts = merge(wts, (beta_end = copy(pr.beta),)); bchk = beta_check(pr)
        logf(@sprintf("β weights at the returned state: Φ %.4e with β frozen there, %.4e with β of the start (ratio %.3f); w below its start value on %.1f %% of the faces (median ln β/β₀ there %.3g); median ln β/β₀ %.3g where β₀ < β*, %.3g where β₀ ≥ β*",
                      bchk.phi_end_beta, bchk.phi_start_beta, bchk.phi_start_beta / bchk.phi_end_beta, 100 * bchk.frac_w_down,
                      bchk.dlnb_w_down, bchk.dlnb_low, bchk.dlnb_high))
    end
    # stationarity at the returned state (pr holds its evaluation): undamped Gauss–Newton step δ from (JᵀWJ + ereg) δ =
    # −JᵀWR and the predicted relative decrease δ·(−JᵀWR)/Φ. Diagnostics only: u and z are not changed.
    gnd = NaN; gn = NaN; its = 0; rel = NaN; cfin = zeros(Int, 2); tf = time(); fin_its = 0; gsrc = :not_evaluated
    if qinfo !== nothing && qinfo.step == steps && qinfo.outcome != :invalid   # a qualification at the returned state
        gnd = qinfo.pred; gn = qinfo.grad_norm; its = qinfo.its; rel = qinfo.true_rel; gsrc = Symbol("stop_check_", qinfo.outcome)
        logf(@sprintf("stationarity: from the stop check at step %d, decrement in [%.3e, %.3e]", steps, qinfo.lower, qinfo.upper))
    elseif stationarity && reason != :user_stop
        wgrad!(pr, rhs); rhs .*= -1
        gn = gnorm(par, rhs)
        p0 = pr.prec; blocks_ok(pr) && (pr.prec = :block)  # the same preconditioner as the stop qualification
        setprec!(pr)
        its, rel = pcg!(Aop!, Minv!, par, pr, δ, rhs; tol = cg_tol, maxit = cg_maxit, cnt = cfin, flag = pfl); fin_its = its
        pr.prec = p0
        pfl[] in PCG_ABNORMAL && logf("stationarity: PCG ended $(pfl[])")
        gnd = gdot(par, δ, rhs) / Φ; gsrc = Symbol("final_solve_", pfl[])
        logf(@sprintf("stationarity: Gauss–Newton decrement %.3e%s, ‖JᵀWR‖ %.3e (CG %d its, rel %.1e)", gnd,
                      pfl[] == :converged ? "" : " (estimate from a solve that ended $(pfl[]))", gn, its, rel))
    end
    info = (reason = reason, gn_decrement = gnd, gn_decrement_source = gsrc, grad_norm = gn, cg_its = its, cg_rel = rel, lm_mu = μ,
            rms0 = sqrt(Φ0 / Wtot), rms = sqrt(Φ / Wtot), phi0_zero = false, weights = wts, stop_check = qinfo,
            work = (cg = ncg, solves = nsolve, aprod = cstep[1], minv = cstep[2], evals = neval, restores = nrest,
                    qual_cg = nqual, qual_aprod = cqual[1], qual_minv = cqual[2], final_cg = fin_its, final_aprod = cfin[1],
                    final_minv = cfin[2], feas_limited = nfeas, cg_abnormal = nabn, switch_step = nsw, step_s = tsteps, qual_s = tqual, final_s = time() - tf, total_s = time() - tstart),
            phi_floor = phi_floor(pr, u), roundoff = rnd, beta_check = bchk)
    w = info.work
    logf(@sprintf("work: steps %d CG its in %d solves (%d A, %d M⁻¹ applications), %d evaluations + %d restorations, %.1f s; qualification %d CG (%d A, %d M⁻¹), %.1f s; final diagnostic %d CG (%d A), %.1f s%s; total %.1f s",
                  w.cg, w.solves, w.aprod, w.minv, w.evals, w.restores, w.step_s, w.qual_cg, w.qual_aprod, w.qual_minv, w.qual_s,
                  w.final_cg, w.final_aprod, w.final_s, fin_its == 0 && qinfo !== nothing && qinfo.step == steps ? " (reused the stop check)" : "",
                  w.total_s) * (trs ? @sprintf("; %d solves repeated with more damping (step_control trust)", ntr) : ""))
    return u, copy(pr.z), Φ0, Φ, steps, kc, info
end

include("PoissonTauAdjoint.jl")

end # module PoissonTau

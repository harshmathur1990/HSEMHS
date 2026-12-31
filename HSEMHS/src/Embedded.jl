# In-memory API for the fixed-B modes (column-hse-z, -ltau, -logm; mhs-poisson-z, -ltau, -logm), for callers
# that embed HSEMHS in their own MPI program (FFNOInversion). The caller owns MPI and threading: nothing here initialises
# or finalises MPI, touches COMM_WORLD, sets BLAS/FFTW threads, reads or writes files (except loading an EOS table when
# given a path) or prints (logging goes to a caller-supplied `logf`).
#
#     ws  = prepare_embedded(comm, mode; axis, x, y, eos, g, column, poisson, view)   # collective, once
#     res = solve_embedded!(ws, lnT, Bx, By, Bz)                                # collective, every evaluation
#     free_embedded!(ws)                                                        # collective, releases communicators
#
# Arrays are rank-local x slabs in (vertical, y, x) order, vertical index 1 = top: z decreasing [m], log10 τ500 increasing or
# log10 m increasing (m the column mass [kg m⁻²]). Ranks own contiguous x ranges given by `block_range` (rank r of `comm` owns slab r) and all of y.
#
# Collective safety: every prepare and solve first runs its local checks (shapes, finiteness, options, files) inside
# `try`, agrees on the outcome over an already valid communicator, and only then enters collective construction or a
# solver; a failure on any rank becomes the same InvalidInput on every rank. Physics failures inside a solve (EOS
# envelope, non-finite fields, folded or collapsed heights, failed continuation) are returned in the status, identical on all ranks.
# This does not cover process death or failures inside MPI itself.

using .Slab
import .PoissonZ, .PoissonTau

const EMBEDDED_MODES = (:column_hse_z, :column_hse_ltau, :mhs_poisson_z, :mhs_poisson_ltau, :column_hse_logm, :mhs_poisson_logm)

# ---------------------------------------------------------------------------------------------------------------------
# options (names, defaults and meaning as in the standalone [column_hse], [tau], [tau_grid] and [poisson] config sections)
# ---------------------------------------------------------------------------------------------------------------------

"""Column HSE on the height grid (`[column_hse]` and `[tau]`). `P_ref` is the resolved anchor pressure [Pa]."""
Base.@kwdef struct ColumnZOptions
    anchor::Symbol = :bottom          # :bottom | :top | :height
    P_ref::Float64 = NaN              # required
    z_ref::Float64 = NaN              # anchor height [m] for anchor = :height
    n_sub::Int = 4
    adapt::Bool = true
    rk_tol::Float64 = 1e-6
    n_sub_max::Int = 64
    tau_top::Symbol = :exp_tail       # :exp_tail | :half_cell | :zero
    H_max::Float64 = 5.0e6
    mu::Float64 = 1.0
end

"""
Column HSE on the τ grid (`[tau_grid]`): no pressure anchor, the top closure P = g τ ρ/χ sets the pressure. With
align = "ptot" the columns are shifted to put one total pressure at one height: `align_reference` (ln of it, Pa) when
finite, else the median bottom total pressure of each solve. That median is not differentiable at the scale of a solver
step once there are many columns (they reorder around it), so a solve that is differentiated across trials (an inversion)
should fix it, e.g. at the median of its first solve (`set_alignment_reference!`).
"""
Base.@kwdef struct ColumnTauOptions
    align::String = "ptot"            # "ptot" | "none"
    align_reference::Float64 = NaN    # ln (P + B²/2μ₀) [Pa] the columns are aligned on; NaN: the median of each solve
end

"""Poisson step on the height grid (`[poisson]`). `rms_atol` > 0 accepts an already balanced start in zero steps."""
Base.@kwdef struct PoissonZOptions
    z_cut_m::Float64 = 1.0e6
    max_steps::Int = 100
    rtol::Float64 = 1e-4
    n_consec::Int = 3
    anchor_w::Float64 = 1.0
    cg_tol::Float64 = 1e-3
    cg_maxit::Int = 80
    rms_atol::Float64 = 0.0
    polish::Int = 0                   # Newton steps (exact Hessian, anchor mean held) after the solve, to the stationary point the adjoint differentiates
end

"""
Gauss–Newton solve on the τ grid (`[poisson]`). `stop = :gn` (default) stops when the predicted relative decrease of a
Gauss–Newton step is below `gn_tol` on `gn_consec` consecutive steps; `stop = :phi` is the earlier rule (ΔΦ/Φ < rtol on
n_consec consecutive steps). `max_steps` bounds the solve in both cases. `cut_frame = :vertical` (default) places the
cut at the vertical depth log10 τ = `logtau_cut`, which is log10 τ_LOS = `logtau_cut` − log10 μ on the line-of-sight
axis; `cut_frame = :los` places it at log10 τ_LOS = `logtau_cut`. The two agree at μ = 1.
"""
Base.@kwdef struct PoissonTauOptions
    logtau_cut::Float64 = -4.0
    cut_frame::Symbol = :vertical     # :vertical | :los
    max_steps::Int = 25
    stop::Symbol = :gn                # :gn | :phi
    gn_tol::Float64 = 1e-3
    gn_consec::Int = 2
    rtol::Float64 = 1e-4
    n_consec::Int = 3
    cg_tol::Float64 = 1e-3
    cg_maxit::Int = 80
    dc_cap_m::Float64 = 3.0e5
    du_cap::Float64 = 2.0
    lm_mu0::Float64 = 0.0
    rms_atol::Float64 = 0.0
    lm::Symbol = :alpha               # :alpha | :gain | :fixed
    forcing::Symbol = :fixed          # :fixed (cg_tol, cg_maxit) | :ew (Eisenstat–Walker, eta_min…eta_max, cap cg_cap)
    cg_cap::Int = 200
    eta_min::Float64 = 0.005
    eta_max::Float64 = 0.1
    precond::Symbol = :fourier        # :fourier | :block | :hybrid | :switch (fourier, then block once CG hits its limit)
    klow::Int = 8
    damping::Symbol = :reg            # :reg | :marquardt (block or hybrid only)
    qual_maxit::Int = 400             # CG budget of the stop qualification (stop = :gn)
    horiz_weight::Float64 = 1.0       # factor on the horizontal weights wc of Φ (sensitivity tests; the regularisation E is unchanged)
    lnp_bound::Float64 = 0.0          # > 0: every solved ln P kept within ± this of the start (diagnostic box; 0 = none)
    cut_dlnp::Float64 = 0.0           # added to ln P of the start on the cut level and below (boundary-pressure sensitivity)
    polish::Int = 0                   # Newton steps (exact Hessian) after the solve, to the stationary point the adjoint differentiates
    balance_model::Symbol = :legacy   # :legacy | :full | :suppressed | :anisotropic
    suppress_beta_star::Float64 = 0.5 # suppressed balance: β*
    aniso_beta_star::Float64 = 0.135  # anisotropic balance: β*, p, ε
    aniso_p::Float64 = 0.62
    aniso_eps::Float64 = 0.0
    beta_update::Symbol = :frozen     # face β of the weighted models: :frozen at the start | :consistent (hybrid only)
    height_reference::Symbol = :auto  # :auto (:tau1 without a cut, else :cut; PoissonTau.resolve_reference) | :cut (unknown height of a column at the cut level) | :tau1 (at log10 τ_LOS = 0; mass axis log10 m = 1.5)
    reliability::Symbol = :none       # :none | :logistic (hybrid only, τ axis): face rows × R_f of the axis (PoissonTau module header)
    reliability_logtau_c::Float64 = -5.5
    reliability_p::Float64 = 3.0
    reliability_min::Float64 = 1e-6
    vertical_quadrature::Symbol = :auto       # :auto (:simpson4 without a cut on the τ axis, else :trapezoid; PoissonTau.resolve_operator) | :trapezoid | :simpson4
    horizontal_derivative::Symbol = :auto     # :auto (:common_height without a cut on the τ axis, else :tau_surface) | :tau_surface | :common_height
    step_control::Symbol = :auto              # :auto (:trust without a cut on the τ axis, else :cap) | :cap | :trust (damping raised when the caps would halve a step)
end

"""
Gauss–Newton solve on the log10 m axis: the options of `PoissonTauOptions` (same solver, same meaning) with the cut given
as `logm_cut`, log10 of the column mass [kg m⁻²]; `cut_frame = :vertical` places it at the vertical column mass, which is
log10 m_LOS = `logm_cut` − log10 μ on the line-of-sight axis. A separate type, so that a τ cut cannot reach a mass axis.
"""
struct PoissonMassOptions
    opts::PoissonTauOptions
end
PoissonMassOptions(; logm_cut::Real = -0.5, kw...) = PoissonMassOptions(PoissonTauOptions(; logtau_cut = Float64(logm_cut), kw...))

"""Column HSE on the log10 m axis (`[tau_grid]`): P = μ g m needs no anchor; the alignment is that of the τ axis."""
const ColumnMassOptions = ColumnTauOptions

"""
Viewing angle (HSEMHS-Scripts/design/tau/VIEWING_ANGLE_DESIGN.md): `mu` = cos θ of the line of sight, `azimuth_deg` = φ from +x toward
+y, `geometry` :plane_parallel (vertical columns, τ along the line of sight = τ_vertical/μ) or :inclined (slanted rays
x = ξ + t_x z, y = η + t_y z through each footprint (ξ, η), t = tan θ (cos φ, sin φ)). τ-mode inputs then hold one line
of sight per footprint on a common log10 τ_LOS axis, column-mass inputs on a common log10 m_LOS axis. The defaults (μ = 1) are the vertical view.
"""
Base.@kwdef struct ViewOptions
    mu::Float64 = 1.0
    azimuth_deg::Float64 = 0.0
    geometry::Symbol = :plane_parallel     # :plane_parallel | :inclined
end

"""Slant vector (t_x, t_y) = tan θ (cos φ, sin φ) of the inclined geometry; (0, 0) for plane-parallel or μ = 1."""
slant(v::ViewOptions) = v.geometry != :inclined || v.mu == 1.0 ? (0.0, 0.0) :
                        (s = sqrt(1 - v.mu^2) / v.mu; (s * cosd(v.azimuth_deg), s * sind(v.azimuth_deg)))

function option_errors(v::ViewOptions)
    e = String[]
    push_if!(e, isfinite(v.mu) && 0 < v.mu <= 1, "view mu must be in (0, 1], got $(v.mu)")
    push_if!(e, isfinite(v.azimuth_deg), "view azimuth_deg must be finite")
    push_if!(e, v.geometry in (:plane_parallel, :inclined), "view geometry must be :plane_parallel or :inclined, got :$(v.geometry)")
    return e
end

"""Height-mode column options with the view's μ (a ColumnZOptions mu ≠ 1 must agree with a view mu ≠ 1)."""
function column_with_view(o::ColumnZOptions, v::ViewOptions)
    v.mu == 1.0 && return o
    (o.mu == 1.0 || o.mu == v.mu) || invalid("column mu = $(o.mu) conflicts with view mu = $(v.mu); give one of them")
    d = Dict{Symbol,Any}(f => getfield(o, f) for f in fieldnames(ColumnZOptions)); d[:mu] = v.mu
    return ColumnZOptions(; d...)
end

"""ViewOptions from the [view] section (validated)."""
function config_view(cfg::Config)
    V = cfg.view
    V.geometry in ("plane_parallel", "inclined") || invalid("view.geometry must be plane_parallel or inclined, got \"$(V.geometry)\"")
    v = ViewOptions(mu = Float64(V.mu), azimuth_deg = Float64(V.azimuth_deg), geometry = Symbol(V.geometry))
    e = option_errors(v)
    isempty(e) || invalid(join(e, "; "))
    return v
end

"""Attributes recording the viewing angle in output files."""
view_attrs(v::ViewOptions) = Dict{String,Any}("view_mu" => v.mu, "view_azimuth_deg" => v.azimuth_deg,
                                              "view_geometry" => String(v.geometry), "view_tx" => slant(v)[1],
                                              "view_ty" => slant(v)[2])

hse_opts(o::ColumnZOptions, g) = HSEOpts(o.anchor, o.P_ref, o.z_ref, g, o.n_sub, o.adapt, o.rk_tol, o.n_sub_max,
                                         o.tau_top, o.H_max, o.mu)

"""Smallest number of solved levels at or below the cut (Poisson z: `h[1]`, `h[end]` and the anchor face need ≥ 2)."""
const POISSON_Z_MIN_LEVELS = 3
"""Smallest number of solved τ levels (k_c … nt); k_c ≥ 2 because the height stencil at k_c uses level k_c − 1."""
const POISSON_TAU_MIN_LEVELS = 3

push_if!(errs, cond, msg) = (cond || push!(errs, msg); errs)

"""Problems with column-z options on the height axis z (top first); empty when valid. Pure: same on every rank."""
function option_errors(o::ColumnZOptions, z::AbstractVector)
    e = String[]
    push_if!(e, o.anchor in (:bottom, :top, :height), "column anchor must be :bottom, :top or :height, got :$(o.anchor)")
    push_if!(e, isfinite(o.P_ref) && o.P_ref > 0, "column P_ref must be a finite positive pressure [Pa], got $(o.P_ref)")
    o.anchor == :height && push_if!(e, isfinite(o.z_ref) && z[end] <= o.z_ref <= z[1],
                                    "column z_ref = $(o.z_ref) m is outside the height axis [$(z[end]), $(z[1])] m")
    push_if!(e, o.n_sub >= 1, "column n_sub must be ≥ 1")
    push_if!(e, o.n_sub_max >= o.n_sub, "column n_sub_max must be ≥ n_sub")
    push_if!(e, o.rk_tol > 0, "column rk_tol must be positive")
    push_if!(e, o.tau_top in (:exp_tail, :half_cell, :zero), "tau_top must be :exp_tail, :half_cell or :zero")
    push_if!(e, o.H_max > 0 && o.mu > 0, "tau H_max and mu must be positive")
    return e
end

function option_errors(o::ColumnTauOptions, lt::AbstractVector)
    e = push_if!(String[], o.align in ("ptot", "none"), "align must be \"ptot\" or \"none\", got \"$(o.align)\"")
    push_if!(e, isnan(o.align_reference) || isfinite(o.align_reference), "align_reference must be finite or NaN")
    push_if!(e, isnan(o.align_reference) || o.align == "ptot", "align_reference needs align = \"ptot\"")
end

function solver_errors(e, o)
    push_if!(e, o.max_steps >= 1, "poisson max_steps must be ≥ 1")
    push_if!(e, o.rtol > 0, "poisson rtol must be positive")
    push_if!(e, o.n_consec >= 1, "poisson n_consec must be ≥ 1")
    push_if!(e, 0 < o.cg_tol < 1, "poisson cg_tol must be in (0, 1)")
    push_if!(e, o.cg_maxit >= 1, "poisson cg_maxit must be ≥ 1")
    push_if!(e, o.rms_atol >= 0, "poisson rms_atol must be ≥ 0")
end

"""Index of the cut level and the number of solved levels for the height axis (`nothing` if the cut is below it)."""
function cut_levels(o::PoissonZOptions, z)
    kc = findfirst(<=(o.z_cut_m), z)
    return kc, kc === nothing ? 0 : length(z) - kc + 1
end
"""The cut on the τ axis of the input (line of sight) for viewing angle μ."""
los_cut(o::PoissonTauOptions, mu) = o.cut_frame == :vertical ? o.logtau_cut - log10(mu) : o.logtau_cut
cut_levels(o::PoissonTauOptions, lt, mu = 1.0) = (kc = argmin(abs.(lt .- los_cut(o, mu))); (kc, length(lt) - kc + 1))

function option_errors(o::PoissonZOptions, z::AbstractVector)
    e = solver_errors(String[], o)
    push_if!(e, o.anchor_w > 0, "poisson anchor_w must be positive")
    push_if!(e, o.polish >= 0, "poisson polish must be ≥ 0")
    kc, n = cut_levels(o, z)
    if kc === nothing
        push!(e, "z_cut_m = $(o.z_cut_m) m lies below the height axis (bottom $(z[end]) m)")
    else
        push_if!(e, n >= POISSON_Z_MIN_LEVELS,
                 "z_cut_m = $(o.z_cut_m) m leaves $n solved level(s) at or below the cut; at least $POISSON_Z_MIN_LEVELS are required")
    end
    return e
end

option_errors(o::PoissonMassOptions, lm::AbstractVector, mu = 1.0; kw...) =
    option_errors(o.opts, lm, mu; cutname = "logm_cut", axname = "log10 m_LOS", mass = true, kw...)

"""`slanted`: the view is the inclined geometry with μ < 1 (`slant` ≠ (0, 0)), which the face balance models refuse;
`mass`: the axis is log10 m (the reliability is refused there)."""
function option_errors(o::PoissonTauOptions, lt::AbstractVector, mu = 1.0; cutname = "logtau_cut", axname = "log10 τ_LOS",
                       slanted::Bool = false, mass::Bool = false)
    e = solver_errors(String[], o)
    push_if!(e, o.cut_frame in (:vertical, :los), "poisson cut_frame must be :vertical or :los, got :$(o.cut_frame)")
    o.cut_frame in (:vertical, :los) || return e
    c = los_cut(o, mu); at = o.logtau_cut == c ? "$cutname = $c" : "$cutname = $(o.logtau_cut) ($axname = $(round(c; digits = 3)) at μ = $mu)"
    push_if!(e, o.dc_cap_m > 0 && o.du_cap > 0, "poisson dc_cap_m and du_cap must be positive")
    push_if!(e, o.stop in (:gn, :phi), "poisson stop must be :gn or :phi, got :$(o.stop)")
    push_if!(e, 0 < o.gn_tol < 1, "poisson gn_tol must be in (0, 1)")
    push_if!(e, o.gn_consec >= 1, "poisson gn_consec must be ≥ 1")
    push_if!(e, o.lm_mu0 >= 0, "poisson lm_mu0 must be ≥ 0")
    push_if!(e, o.lm in (:alpha, :gain, :fixed), "poisson lm must be :alpha, :gain or :fixed, got :$(o.lm)")
    push_if!(e, o.forcing in (:fixed, :ew), "poisson forcing must be :fixed or :ew, got :$(o.forcing)")
    push_if!(e, o.cg_cap >= 1, "poisson cg_cap must be ≥ 1")
    push_if!(e, 0 < o.eta_min <= o.eta_max < 1, "poisson eta_min and eta_max must satisfy 0 < eta_min ≤ eta_max < 1")
    push_if!(e, o.precond in (:fourier, :block, :hybrid, :switch), "poisson precond must be :fourier, :block, :hybrid or :switch, got :$(o.precond)")
    push_if!(e, o.klow >= 0, "poisson klow must be ≥ 0")
    push_if!(e, o.qual_maxit >= 1, "poisson qual_maxit must be ≥ 1")
    push_if!(e, isfinite(o.horiz_weight) && o.horiz_weight > 0, "poisson horiz_weight must be finite and > 0")
    push_if!(e, o.horiz_weight == 1 || o.polish == 0, "poisson horiz_weight ≠ 1 is not implemented with polish > 0")
    push_if!(e, isfinite(o.lnp_bound) && o.lnp_bound >= 0, "poisson lnp_bound must be finite and ≥ 0")
    push_if!(e, isfinite(o.cut_dlnp), "poisson cut_dlnp must be finite")
    push_if!(e, (o.lnp_bound == 0 && o.cut_dlnp == 0) || o.polish == 0, "poisson lnp_bound and cut_dlnp are not implemented with polish > 0")
    push_if!(e, o.polish >= 0, "poisson polish must be ≥ 0")
    push_if!(e, o.damping in (:reg, :marquardt), "poisson damping must be :reg or :marquardt, got :$(o.damping)")
    push_if!(e, o.damping != :marquardt || o.precond in (:block, :hybrid), "poisson damping = :marquardt needs precond :block or :hybrid")
    push_if!(e, o.balance_model in (:legacy, :full, :suppressed, :anisotropic),
             "poisson balance_model must be :legacy, :full, :suppressed or :anisotropic, got :$(o.balance_model)")
    if o.balance_model in (:full, :suppressed, :anisotropic)      # first version of the face balance models
        b = o.balance_model
        push_if!(e, !slanted, "poisson balance_model = :$b is not implemented for the inclined geometry with mu < 1 (plane_parallel is)")
        push_if!(e, o.polish == 0, "poisson balance_model = :$b is not implemented with polish > 0")
        push_if!(e, o.horiz_weight == 1, "poisson balance_model = :$b is not implemented with horiz_weight ≠ 1")
    end
    push_if!(e, isfinite(o.suppress_beta_star) && o.suppress_beta_star > 0, "poisson suppress_beta_star must be finite and > 0")
    push_if!(e, isfinite(o.aniso_beta_star) && o.aniso_beta_star > 0, "poisson aniso_beta_star must be finite and > 0")
    push_if!(e, isfinite(o.aniso_p) && o.aniso_p > 0, "poisson aniso_p must be finite and > 0")
    push_if!(e, isfinite(o.aniso_eps) && o.aniso_eps >= 0, "poisson aniso_eps must be finite and ≥ 0")
    push_if!(e, o.beta_update in (:frozen, :consistent), "poisson beta_update must be :frozen or :consistent, got :$(o.beta_update)")
    push_if!(e, o.beta_update != :consistent || (o.balance_model == :anisotropic && o.aniso_eps > 0),
             "beta_update = consistent is implemented for the hybrid model only (balance_model = anisotropic, aniso_eps > 0)")
    push_if!(e, o.height_reference in (:auto, :cut, :tau1), "poisson height_reference must be :auto, :cut or :tau1, got :$(o.height_reference)")
    push_if!(e, o.height_reference != :tau1 || o.polish == 0, "poisson height_reference = :tau1 is not implemented with polish > 0")
    push_if!(e, o.reliability in (:none, :logistic), "poisson reliability must be :none or :logistic, got :$(o.reliability)")
    if o.reliability == :logistic
        push_if!(e, o.balance_model == :anisotropic && o.aniso_eps > 0,
                 "reliability is implemented for the hybrid model only (balance_model = anisotropic, aniso_eps > 0)")
        push_if!(e, !mass, "reliability is implemented on the log10 τ axis only (log τ is not the fixed axis of the mass modes)")
        push_if!(e, isfinite(o.reliability_logtau_c), "poisson reliability_logtau_c must be finite")
        push_if!(e, isfinite(o.reliability_p) && o.reliability_p > 0, "poisson reliability_p must be finite and > 0")
        push_if!(e, 0 < o.reliability_min <= 1, "poisson reliability_min must be in (0, 1]")
    end
    push_if!(e, o.vertical_quadrature in (:auto, :trapezoid, :simpson4),
             "poisson vertical_quadrature must be :auto, :trapezoid or :simpson4, got :$(o.vertical_quadrature)")
    push_if!(e, o.horizontal_derivative in (:auto, :tau_surface, :common_height),
             "poisson horizontal_derivative must be :auto, :tau_surface or :common_height, got :$(o.horizontal_derivative)")
    push_if!(e, o.step_control in (:auto, :cap, :trust), "poisson step_control must be :auto, :cap or :trust, got :$(o.step_control)")
    if o.vertical_quadrature == :simpson4 || o.horizontal_derivative == :common_height
        push_if!(e, !mass, "vertical_quadrature = simpson4 and horizontal_derivative = common_height are implemented on the log10 τ axis only")
        push_if!(e, !slanted, "vertical_quadrature = simpson4 and horizontal_derivative = common_height are not implemented for the inclined geometry with mu < 1")
        push_if!(e, o.polish == 0, "vertical_quadrature = simpson4 and horizontal_derivative = common_height are not implemented with polish > 0")
    end
    push_if!(e, lt[1] <= c <= lt[end], "$at is outside the axis [$(lt[1]), $(lt[end])]")
    kc, n = cut_levels(o, lt, mu)
    push_if!(e, kc >= 2, "$at selects the top level; the cut must leave at least one fixed level above it")
    push_if!(e, n >= POISSON_TAU_MIN_LEVELS, "$at leaves $n solved level(s); at least $POISSON_TAU_MIN_LEVELS are required")
    return e
end

# ---------------------------------------------------------------------------------------------------------------------
# two-stage collective checks
# ---------------------------------------------------------------------------------------------------------------------

"""All ranks' messages (empty strings dropped), gathered on every rank of `comm`."""
function gather_messages(comm::MPI.Comm, msg::AbstractString)
    bytes = Vector{UInt8}(codeunits(String(msg)))
    counts = MPI.Allgather(Int32(length(bytes)), comm)
    all = Vector{UInt8}(undef, sum(counts))
    MPI.Allgatherv!(bytes, MPI.VBuffer(all, counts), comm)
    out = String[]; off = 0
    for c in counts
        c > 0 && push!(out, String(all[off+1:off+c]))
        off += c
    end
    return out
end

"""
    agree(f, comm, stage) -> value of f()

Run the rank-local checks `f()` on every rank, catching any error, then agree over `comm` (one Allreduce, plus an
Allgatherv only on failure). If any rank failed, every rank throws the same InvalidInput listing each failing rank's
message; otherwise every rank returns its own value. `comm` must already be valid on all ranks.
"""
function agree(f, comm::MPI.Comm, stage::AbstractString)
    val = nothing; msg = ""
    try
        val = f()
    catch e
        e isa InterruptException && rethrow()
        msg = "rank $(MPI.Comm_rank(comm)): " * (e isa InvalidInput ? e.msg : sprint(showerror, e))
    end
    nfail = MPI.Allreduce(isempty(msg) ? 0 : 1, +, comm)
    nfail == 0 && return val
    invalid("$stage failed on $nfail rank(s): " * join(gather_messages(comm, msg), "; "))
end

# ---------------------------------------------------------------------------------------------------------------------
# status, result and workspace
# ---------------------------------------------------------------------------------------------------------------------

"""
Outcome of one embedded solve, identical on every rank.

`valid` is true when the returned fields are physically usable: EOS clean, all finite, P, ρ, χ₅₀₀ > 0, heights strictly
decreasing and τ strictly increasing down every column, and (Poisson z) the hydrostatic continuation above the cut
succeeded. `reason` is the first failed check (:eos_out_of_envelope, :continuation_failed, :nonfinite, :nonpositive,
:folded: heights rise or τ falls, :collapsed: equal heights of adjacent levels) or else the solver's stopping reason (:converged, :no_descent, :domain_limited (τ grid: status `stalled`), :max_steps, :unresolved (τ grid, stop = :gn: the
stop qualification did not decide the threshold; status `stalled`, details in stats["stop_check"]); column modes:
:converged). The
Poisson stopping rule is on relative decreases of Φ, which does not prove stationarity: `gn_decrement` (the relative
decrease of Φ one further undamped Gauss–Newton step would predict) and `grad_norm` = ‖JᵀWR‖ measure it, `cg_its` and
`cg_rel` describe that last linear solve, and `lm_mu` is the final Levenberg–Marquardt damping (τ grid). `phi0`/`phi`
are the absolute objective at the start/end, `rms0`/`rms` = √(Φ/ΣW); `phi0_zero` marks Φ₀ = 0 (ratios undefined).
`counts` holds the global number of nodes or columns per failed check, `stats` the column-stage statistics and (τ grid)
the solver's work (stats["work"]: operator and preconditioner products, CG iterations, abnormal CG exits, seconds), the
round-off acceptance (stats["roundoff"]: none | start | no_descent; stats["phi_floor"]), the stop qualification
(stats["stop_check"], solved with column blocks where the grid has them; its outcome and interval [lower, upper] are the
authoritative statement about the gn_tol threshold) and stats["gn_decrement_source"], where the scalar `gn_decrement`
(always a computed estimate, bᵀx/Φ of an inexact solve) comes from: "stop_check_<outcome>" (qualified, not_stationary,
undecided, invalid) at the returned state, "final_solve_<PCG outcome>" (converged: its residual tolerance was met, which
is not an error bound on the decrement; maxit or an abnormal exit: a rougher estimate), or "not_evaluated" (EOS failure,
a start accepted at round-off or within rms_atol, where gn_decrement = grad_norm = 0 are conventional, not computed).
"""
Base.@kwdef mutable struct EquilibriumStatus
    status::SolverStatus = converged
    reason::Symbol = :converged
    valid::Bool = true
    steps::Int = 0
    phi0::Float64 = NaN
    phi::Float64 = NaN
    rms0::Float64 = NaN
    rms::Float64 = NaN
    phi0_zero::Bool = false
    gn_decrement::Float64 = NaN
    grad_norm::Float64 = NaN
    cg_its::Int = 0
    cg_rel::Float64 = NaN
    lm_mu::Float64 = NaN
    eos_violations::Int = 0
    counts::Dict{Symbol,Int} = Dict{Symbol,Int}()
    stats::Dict{String,Any} = Dict{String,Any}()
    messages::Vector{String} = String[]
    seconds::Float64 = 0.0
end

"""
Fields of one solve on this rank's slab, (vertical, y, x), SI: `lnP` = ln(P/Pa), `Pgas` [Pa], `rho` [kg m⁻³], `ne`
[m⁻³], `chi500` [m⁻¹] (extinction per length at 5000 Å, absorption + scattering, from the same EOS table as ρ and nₑ),
`tau500`, `logtau500`, `z` [m] (the native axis broadcast for height modes; the reconstructed, gauged heights for τ
modes), `z_tau1` (y, x) [m], `eos_flags` (EOS bit mask per node), `Pgas_start` (the column-HSE start of the Poisson
modes, else equal to Pgas). The arrays are workspace buffers, overwritten by the next `solve_embedded!` on the same
workspace; keep a result across solves with `snapshot`.
"""
mutable struct EquilibriumResult
    lnP::Array{Float64,3}
    Pgas::Array{Float64,3}
    rho::Array{Float64,3}
    ne::Array{Float64,3}
    chi500::Array{Float64,3}
    tau500::Array{Float64,3}
    logtau500::Array{Float64,3}
    z::Array{Float64,3}
    z_tau1::Matrix{Float64}
    eos_flags::Array{UInt8,3}
    Pgas_start::Array{Float64,3}
    status::EquilibriumStatus
end

function EquilibriumResult(nk::Int, ny::Int, nx::Int)
    A() = fill(NaN, nk, ny, nx)
    return EquilibriumResult(A(), A(), A(), A(), A(), A(), A(), A(), fill(NaN, ny, nx), zeros(UInt8, nk, ny, nx), A(),
                             EquilibriumStatus())
end

"""Owned deep copy of a result (independent of later solves on the workspace)."""
snapshot(r::EquilibriumResult) = deepcopy(r)

mutable struct EmbeddedWorkspace
    mode::Symbol
    par::ParCtx
    axis::Vector{Float64}             # z [m] top first, or log10 τ500 or log10 m [kg m⁻²] increasing
    x::Vector{Float64}
    y::Vector{Float64}
    dx::Float64
    dy::Float64
    eos::EOSTable
    g::Float64
    column::Union{ColumnZOptions,ColumnTauOptions}
    poisson::Union{Nothing,PoissonZOptions,PoissonTauOptions}
    fft::Union{Nothing,SlabFFT}
    res::EquilibriumResult
    logf::Any
    progress::Bool
    view::ViewOptions
    warm::Any                         # mhs-poisson-ltau, -logm: (ln P on levels k_c…, cut heights) of the last valid solve and of its column HSE, or nothing
    tape::Any                         # what adjoint_embedded! needs from the last solve when it was recorded (Adjoint.jl), or nothing
    layer_scales::Any                 # Poisson modes: fixed layer scales of Φ's weights (set_layer_scales!), or nothing (medians)
    cache::Dict{Symbol,Any}           # buffers reused by every solve, record, adjoint and tangent (`buffer!`, `record_buffers!`)
end

height_mode(mode) = mode in (:column_hse_z, :mhs_poisson_z)
poisson_mode(mode) = mode in (:mhs_poisson_z, :mhs_poisson_ltau, :mhs_poisson_logm)
mass_mode(mode) = mode in (:column_hse_logm, :mhs_poisson_logm)
"""The Gauss–Newton solve on the τ or the mass axis (PoissonTau)."""
gn_mode(mode) = mode in (:mhs_poisson_ltau, :mhs_poisson_logm)

"""
    buffer!(ws, name, dims = slab) -> Array{Float64}

The workspace's buffer `name`, allocated on the first call and the same array afterwards, so that repeated solves,
adjoints and tangents do not allocate (and do not drive the garbage collector). Its contents are what its last user left:
callers overwrite or fill it. Each name has one user at a time.
"""
function buffer!(ws::EmbeddedWorkspace, name::Symbol, dims::NTuple{N,Int} = (length(ws.axis), ws.par.block.ny, ws.par.block.nx)) where {N}
    a = get(ws.cache, name, nothing)
    a isa Array{Float64,N} && size(a) == dims && return a
    b = zeros(dims)
    ws.cache[name] = b
    return b
end

"""
Per-chunk scratch of a `@cols` loop kept in the workspace (`scratch_pool!`): one item per chunk of the loop, handed out by
`take_scratch!` in the loop's setup, so that the scratch (and the capacity its vectors grew to) is reused by every call.
"""
mutable struct ScratchPool{T}
    items::Vector{T}
    next::Threads.Atomic{Int}
end

"""
    scratch_pool!(ws, name, T, make) -> ScratchPool{T}

The workspace's pool `name` of scratch items of type `T` (made by `make()`), one per chunk of a `@cols` loop over the
slab's columns, ready for one loop: each chunk's setup calls `take_scratch!` once and gets its own item.
"""
function scratch_pool!(ws::EmbeddedWorkspace, name::Symbol, ::Type{T}, make) where {T}
    nch = Slab.colchunks(ws.par.block.nx * ws.par.block.ny)[1]
    p = get(ws.cache, name, nothing)
    if !(p isa ScratchPool{T}) || length(p.items) < nch
        p = ScratchPool{T}(T[make() for _ in 1:nch], Threads.Atomic{Int}(0)); ws.cache[name] = p
    end
    p.next[] = 0
    return p::ScratchPool{T}
end
take_scratch!(p::ScratchPool) = p.items[Threads.atomic_add!(p.next, 1) + 1]

"""Owned global x indices of this workspace's slab."""
owned_columns(ws::EmbeddedWorkspace) = owned_x(ws.par)

"""
    alignment_reference(ws) -> Float64

ln of the total pressure [Pa] the last solve aligned the columns on (τ and column-mass grids, align = "ptot"): the fixed
reference when one is set, else that solve's median bottom total pressure. NaN before a solve or without alignment.
"""
function alignment_reference(ws::EmbeddedWorkspace)
    ws.column isa ColumnTauOptions && ws.column.align == "ptot" || return NaN
    log(get(ws.res.status.stats, "align_total_pressure_Pa", NaN))
end

"""
    set_alignment_reference!(ws, lnp) -> ws

Fix the total pressure the columns are aligned on at exp(`lnp`) Pa for every later solve (NaN restores the median of
each solve). The record of an earlier solve keeps the reference it used, so its derivatives are unchanged. Collective
in effect: every rank must set the same value.
"""
function set_alignment_reference!(ws::EmbeddedWorkspace, lnp::Real)
    ws.column isa ColumnTauOptions || invalid("an alignment reference needs a τ or column-mass mode, not :$(ws.mode)")
    o = ColumnTauOptions(align = ws.column.align, align_reference = Float64(lnp))
    e = option_errors(o, ws.axis); isempty(e) || invalid(join(e, "; "))
    ws.column = o
    return ws
end

"""
    layer_scales(ws) -> NamedTuple or nothing

The layer scales of Φ's weights the last Poisson solve used: (H = H̄ per solved layer, dz = Δz̄ per face) on the τ and
mass grids, (H = H̄,) on the height grid; `nothing` before a Poisson solve. By default they are the layer medians of the
start (P/(ρ g), and the face heights' differences), which are not differentiable at the scale of a solver step once
there are many columns; an inversion fixes them (`set_layer_scales!`), e.g. at those of its first solve.
"""
layer_scales(ws::EmbeddedWorkspace) = get(ws.res.status.stats, "layer_scales", nothing)

"""
    set_layer_scales!(ws, scales) -> ws

Fix the layer scales of Φ's weights for every later Poisson solve (`scales` as `layer_scales` returns them; `nothing`
restores the medians of each solve). Their lengths must match the solved layers (the cut level and the axis). The record
of an earlier solve keeps the scales it used. Every rank must set the same values.
"""
function set_layer_scales!(ws::EmbeddedWorkspace, scales)
    poisson_mode(ws.mode) || invalid("layer scales belong to the Poisson modes, not :$(ws.mode)")
    if scales !== nothing
        fields = height_mode(ws.mode) ? (:H,) : (:H, :dz)
        all(f -> hasproperty(scales, f), fields) || invalid("layer scales need the fields $(join(fields, ", "))")
        all(f -> all(v -> isfinite(v) && v > 0, getproperty(scales, f)), fields) ||
            invalid("layer scales must be finite and positive")
        scales = NamedTuple{fields}(Tuple(Float64.(collect(getproperty(scales, f))) for f in fields))
    end
    ws.layer_scales = scales
    return ws
end

"""Global x range rank `r` of `nranks` owns for NX columns (the slab layout `prepare_embedded` uses)."""
slab_range(NX::Int, nranks::Int, r::Int) = (b = block_range(NX, nranks, r); b[1]:b[1]+b[2]-1)

function uniform_spacing(name, v)
    length(v) >= 2 || invalid("$name needs at least 2 points")
    all(isfinite, v) || invalid("$name has non-finite values")
    d = diff(v)
    all(>(0), d) || invalid("$name must be strictly increasing")
    maximum(abs.(d .- d[1])) <= 1e-9 * abs(d[1]) || invalid("$name must be uniformly spaced (to 1e-9)")
    return d[1]
end

"""
    prepare_embedded(comm, mode; axis, x, y, eos, g, column, poisson=nothing, logf=s->nothing, progress=false,
                     view=ViewOptions(), eos_model=nothing) -> EmbeddedWorkspace

Collective over `comm`. `mode` ∈ $(EMBEDDED_MODES). `axis` is the height axis z [m] (top first, decreasing) for the
height modes, the log10 τ500 axis (increasing) for the τ modes or the log10 m axis (increasing; m [kg m⁻²] along the line of
sight) for the column-mass modes; `x`, `y` are the global, uniform, increasing horizontal
axes [m]; `eos` an EOSTable or the path of one (loaded once per rank); `g` [m s⁻²]; `column` a ColumnZOptions (height
modes) or ColumnTauOptions (τ and column-mass modes); `poisson` a PoissonZOptions / PoissonTauOptions / PoissonMassOptions for
the Poisson modes. The slab
context duplicates `comm`; release it with `free_embedded!`. `progress = true` (typically on one rank) shows a
progress bar over this rank's columns during column HSE. `view` (a ViewOptions) is the viewing angle, fixed for the
workspace: in the τ modes the axis is then τ along the line of sight (plane-parallel or inclined geometry); in the height
modes μ and the geometry only change the returned τ (τ_LOS at the grid points; z_tau1 on the ray footprints).
`eos_model` ("lte" or "nlte"), when given, must be the EOS model of the table (`eos_model(table)`); NLTE tables also give
the atomic neutral hydrogen and proton densities, `hydrogen(table, ln T, ln P)`.
"""
function prepare_embedded(comm::MPI.Comm, mode::Symbol; axis, x, y, eos, g, column, poisson = nothing,
                          logf = s -> nothing, progress::Bool = false, view::ViewOptions = ViewOptions(),
                          eos_model::Union{Nothing,AbstractString} = nothing)
    # stage 1: local checks and the EOS table, agreed before any collective construction
    local_state = agree(comm, "prepare_embedded($mode)") do
        mode in EMBEDDED_MODES || invalid("mode must be one of $(EMBEDDED_MODES), got :$mode")
        ax = Float64.(collect(axis)); xs = Float64.(collect(x)); ys = Float64.(collect(y))
        length(ax) >= 3 || invalid("vertical axis needs at least 3 levels, got $(length(ax))")
        all(isfinite, ax) || invalid("vertical axis has non-finite values")
        if height_mode(mode)
            all(<(0), diff(ax)) || invalid("height axis must be strictly decreasing (top first) [m]")
            column isa ColumnZOptions || invalid("height modes take column::ColumnZOptions")
        else
            all(>(0), diff(ax)) || invalid("$(mass_mode(mode) ? "log10 m" : "log10 τ500") axis must be strictly increasing (top first)")
            column isa ColumnTauOptions || invalid("τ and column-mass modes take column::ColumnTauOptions")
        end
        dx = uniform_spacing("x", xs); dy = uniform_spacing("y", ys)
        isfinite(g) && g > 0 || invalid("gravity g must be finite and positive, got $g")
        verrs = option_errors(view)
        isempty(verrs) || invalid(join(verrs, "; "))
        col = height_mode(mode) && column isa ColumnZOptions ? column_with_view(column, view) : column
        errs = option_errors(col, ax)
        if poisson_mode(mode)
            want = height_mode(mode) ? PoissonZOptions : mass_mode(mode) ? PoissonMassOptions : PoissonTauOptions
            poisson isa want || invalid("mode :$mode takes poisson::$want")
            append!(errs, height_mode(mode) ? option_errors(poisson, ax) :
                          option_errors(poisson, ax, view.mu; slanted = slant(view) != (0.0, 0.0)))
        else
            poisson === nothing || invalid("mode :$mode takes no poisson options")
        end
        isempty(errs) || invalid(join(errs, "; "))
        msg = slab_check(length(xs), MPI.Comm_size(comm))
        msg === nothing || invalid(msg)
        tab = eos isa EOSTable ? eos : eos isa AbstractString ? load_table(eos) :
              invalid("eos must be an EOSTable or a table path")
        eos_model === nothing || eos_model in ("lte", "nlte") || invalid("eos_model must be \"lte\" or \"nlte\", got \"$eos_model\"")
        eos_model === nothing || HSEMHS.eos_model(tab) == eos_model ||
            invalid("the EOS table is an $(uppercase(HSEMHS.eos_model(tab))) table, but eos_model = \"$eos_model\"")
        (ax, xs, ys, dx, dy, tab, col)
    end
    ax, xs, ys, dx, dy, tab, col = local_state
    poisson isa PoissonMassOptions && (poisson = poisson.opts)   # checked: from here the solver options of both axes
    # stage 2: collective construction (all ranks reach this point together)
    par = slab_par(comm, length(xs), length(ys), length(ax))
    b = par.block
    fft = nothing
    if poisson_mode(mode)
        _, n = height_mode(mode) ? cut_levels(poisson, ax) : cut_levels(poisson, ax, view.mu)
        fft = SlabFFT(par, n, length(ys))
    end
    res = EquilibriumResult(length(ax), length(ys), b.nx)
    return EmbeddedWorkspace(mode, par, ax, xs, ys, dx, dy, tab, Float64(g), col, poisson, fft, res, logf, progress,
                             view, nothing, nothing, nothing, Dict{Symbol,Any}())
end

"""Release the communicators of the workspace's slab context (collective). The workspace cannot be used afterwards."""
free_embedded!(ws::EmbeddedWorkspace) = (free_parallel!(ws.par); ws.fft = nothing; nothing)

prepare_column_hse_z(comm; kw...) = prepare_embedded(comm, :column_hse_z; kw...)
prepare_column_hse_ltau(comm; kw...) = prepare_embedded(comm, :column_hse_ltau; kw...)
prepare_mhs_poisson_z(comm; kw...) = prepare_embedded(comm, :mhs_poisson_z; kw...)
prepare_mhs_poisson_ltau(comm; kw...) = prepare_embedded(comm, :mhs_poisson_ltau; kw...)
prepare_column_hse_logm(comm; kw...) = prepare_embedded(comm, :column_hse_logm; kw...)
prepare_mhs_poisson_logm(comm; kw...) = prepare_embedded(comm, :mhs_poisson_logm; kw...)

# ---------------------------------------------------------------------------------------------------------------------
# solve
# ---------------------------------------------------------------------------------------------------------------------

"""
    solve_embedded!(ws, lnT, Bx=nothing, By=nothing, Bz=nothing) -> EquilibriumResult

Collective. `lnT` = ln(T/K) and the cell-centred field [T] on this rank's slab, (vertical, y, x). B is required for the
Poisson modes and for column-hse-ltau, -logm with align = "ptot"; `nothing` means zero otherwise. T and B are not modified.
Returns `ws.res` (buffers reused by the next solve; see `snapshot`).
`lnne` = ln(nₑ/m⁻³) on the slab, column modes on the height or τ grid only: the electron density is taken as given and P and ρ
follow from (T, nₑ) through the EOS at every level, with no hydrostatic integration (B and the alignment are not used).
`res.ne` is then exactly the given nₑ; on the τ grid the heights are ∫ μ dτ/χ₅₀₀, gauged as usual.
`start` (mhs-poisson-ltau, -logm): `:column_hse` (default) starts the solved region from the column HSE; `:previous` from the
last valid solution of this workspace, corrected by the change of the column HSE (warm start for inversion loops,
HSEMHS-Scripts/design/tau/SOLVER_TIME_DESIGN.md D4b), or from the column HSE when there is none; `:given` from
`start_state` = (lnP = ln P, z = heights [m]) on the slab, (vertical, y, x), e.g. an earlier output of the same cube
(`[poisson] start_file`): ln P on every level (so the fixed cut pressure is the given one) and the heights above and at
the cut (slot 1: z at the cut or at the τ = 1 level, `height_reference`; the heights below follow from ln P). The column
HSE still runs (stats, the next warm start); weights are formed at the given start as at any other. Forward only: not
with `record = true` (the adjoint and tangent differentiate the column-HSE start). `status.stats["start"]` records which was used.
`checkpoint`, `resume` (mhs-poisson-ltau, -logm; forward only): passed to `PoissonTau.solve_tau` (checkpoint = (every, stop,
write), the writer called collectively with the solver state every `every` steps and at a stop file; resume = such a state,
with `start = :given` and start_state.lnP = its u: the solve continues the checkpointed one, same Φ and step count; not with
polish > 0). A solve ended by the stop file has reason :user_stop (status max_iter; the driver exits 0).
"""
function solve_embedded!(ws::EmbeddedWorkspace, lnT::AbstractArray{<:Real,3}, Bx = nothing, By = nothing, Bz = nothing;
                         start::Symbol = :column_hse, start_state = nothing, lnne = nothing, record::Bool = false,
                         checkpoint = nothing, resume = nothing)
    t0 = time()
    end_record!(ws)                                                   # any solve ends the previous record
    par = ws.par; b = par.block; shp = (length(ws.axis), b.ny, b.nx)
    colt = ws.mode in (:column_hse_ltau, :column_hse_logm)
    needB = lnne === nothing && (poisson_mode(ws.mode) || (colt && ws.column.align == "ptot"))
    inputs = agree(par.comm, "solve_embedded!($(ws.mode)) input") do
        start in (:column_hse, :previous, :given) || invalid("start must be :column_hse, :previous or :given, got :$start")
        start == :column_hse || gn_mode(ws.mode) || invalid("start = :$start applies to mhs-poisson-ltau and -logm only")
        (start == :given) == (start_state !== nothing) || invalid("start = :given goes with start_state = (lnP, z), and only with it")
        checkpoint === nothing && resume === nothing || gn_mode(ws.mode) || invalid("checkpoint and resume apply to mhs-poisson-ltau and -logm only")
        resume === nothing || start == :given || invalid("resume needs start = :given with start_state.lnP = the checkpoint's ln P")
        resume === nothing || ws.poisson.polish == 0 || invalid("resume is not implemented with polish > 0")
        (checkpoint === nothing && resume === nothing) || !record || invalid("checkpoint and resume are forward only: no record = true")
        if start == :given
            record && invalid("start = :given is forward only: no record = true (the adjoint and tangent differentiate the column-HSE start)")
            for nm in (:lnP, :z)
                a = getproperty(start_state, nm)
                size(a) == shp || invalid("start_state.$nm has size $(size(a)); this rank's slab is $shp (vertical, y, x)")
                all(isfinite, a) || invalid("start_state.$nm has non-finite values")
            end
        end
        size(lnT) == shp || invalid("lnT has size $(size(lnT)); this rank's slab is $shp (vertical, y, x)")
        all(isfinite, lnT) || invalid("lnT has non-finite values")
        if lnne !== nothing
            ws.mode in (:column_hse_z, :column_hse_ltau) || invalid("lnne applies to column-hse-z and column-hse-ltau, not :$(ws.mode)")
            size(lnne) == shp || invalid("lnne has size $(size(lnne)); this rank's slab is $shp (vertical, y, x)")
            all(isfinite, lnne) || invalid("lnne has non-finite values")
        end
        Bs = (Bx, By, Bz)
        if all(isnothing, Bs)
            needB && invalid("mode :$(ws.mode)$(colt ? " with align = \"ptot\"" : "") needs Bx, By, Bz")
            Bs = (fill!(buffer!(ws, :zero_Bx), 0.0), fill!(buffer!(ws, :zero_By), 0.0), fill!(buffer!(ws, :zero_Bz), 0.0))
        else
            any(isnothing, Bs) && invalid("give all of Bx, By, Bz or none")
            for (nm, B) in zip(("Bx", "By", "Bz"), Bs)
                size(B) == shp || invalid("$nm has size $(size(B)); expected $shp")
                all(isfinite, B) || invalid("$nm has non-finite values")
            end
        end
        # ln T copied into a workspace buffer (the stages and the record read it; the caller may change its array)
        (copyto!(buffer!(ws, :lnT_in), lnT), map(B -> B isa Array{Float64,3} ? B : Float64.(B), Bs))
    end
    lT, (bx, by, bz) = inputs
    st = EquilibriumStatus()
    res = ws.res
    rec = record && lnne === nothing ? record_buffers!(ws) : nothing
    st.stats["ne_given"] = lnne !== nothing
    if lnne !== nothing
        ne_given!(ws, lT, Float64.(lnne), st)
        res.Pgas_start .= res.Pgas
    elseif ws.mode == :column_hse_z
        column_z!(ws, lT, st; rec = rec)
        res.Pgas_start .= res.Pgas
    elseif ws.mode == :mhs_poisson_z
        column_z!(ws, lT, st; rec = rec)
        res.Pgas_start .= res.Pgas
        st.valid && poisson_z!(ws, lT, bx, by, bz, st)
    elseif colt
        column_ltau!(ws, lT, bx, by, bz, st; rec = rec)
        res.Pgas_start .= res.Pgas
    else
        column_ltau!(ws, lT, bx, by, bz, st; rec = rec)
        res.Pgas_start .= res.Pgas
        kc = cut_levels(ws.poisson, ws.axis, ws.view.mu)[1]
        col = (res.lnP[kc:end, :, :], res.z[kc, :, :])                 # this column HSE, for the next warm start
        st.valid && poisson_ltau!(ws, lT, bx, by, bz, st; warm = start == :previous ? ws.warm : nothing, rec = rec,
                                  given = start_state, checkpoint = checkpoint, resume = resume)
    end
    st.valid && check_fields!(ws, st)
    if gn_mode(ws.mode) && st.valid                                   # an invalid solve keeps the earlier warm start
        ws.warm = (res.lnP[kc:end, :, :], res.z[kc, :, :], col...)
    end
    st.stats["view_mu"] = ws.view.mu; st.stats["view_azimuth_deg"] = ws.view.azimuth_deg
    st.stats["view_geometry"] = String(ws.view.geometry)
    st.status = !st.valid ? eos_failure : st.reason == :converged ? converged :
                st.reason == :max_steps ? max_iter : stalled
    st.seconds = time() - t0
    res.status = st
    record && (ws.tape = lnne === nothing ? finish_record!(ws, rec, lT, bx, by, bz) : (ne_given = true,))
    return res
end

"""Mark the status invalid with `reason` (only the first failure is kept as the reason)."""
function fail!(st::EquilibriumStatus, reason::Symbol, n::Int, msg::AbstractString)
    st.counts[reason] = n
    push!(st.messages, msg)
    if st.valid
        st.valid = false
        st.reason = reason
    end
    return st
end

"""
ln P at which the EOS gives ln nₑ = `lnne` at `X` = ln T; NaN if no state in the EOS has that nₑ. nₑ grows with P at fixed T, so a
bracket is grown from the ideal-gas guess and closed by regula falsi (Illinois), tolerance `tol` in ln nₑ.
"""
function lnP_from_lnne(eos, X::Float64, lnne::Float64; tol::Float64 = 1e-11)
    f(Y) = state(eos, X, Y)[2] - lnne
    a = b = lnne + X + log(K_B); fa = fb = f(a); step = 0.5
    for _ in 1:60
        (isfinite(fa) && fa <= 0 && isfinite(fb) && fb >= 0) && break
        (isfinite(fa) && fa <= 0) || (a -= step; fa = f(a))
        (isfinite(fb) && fb >= 0) || (b += step; fb = f(b))
        step *= 1.3
    end
    (isfinite(fa) && fa <= 0 && isfinite(fb) && fb >= 0) || return NaN
    fa == 0 && return a
    fb == 0 && return b
    for _ in 1:200
        c = (a * fb - b * fa) / (fb - fa); fc = f(c)
        isfinite(fc) || (c = (a + b) / 2; fc = f(c))
        isfinite(fc) || return NaN
        (abs(fc) < tol || b - a < tol) && return c
        if fc < 0
            a = c; fa = fc; fb /= 2
        else
            b = c; fb = fc; fa /= 2
        end
    end
    return (a + b) / 2
end

"""Column modes with a given nₑ: P from (T, nₑ) through the EOS at every level, no hydrostatic integration. Fills lnP, Pgas, ρ, nₑ, χ,
τ and z: heights are the axis on the height grid (τ integrated on them); on the τ grid z = ∫ μ dτ/χ₅₀₀, gauged to mean z(τ = 1) = 0."""
function ne_given!(ws::EmbeddedWorkspace, lT, lnne, st)
    par = ws.par; res = ws.res; nk, ny, nx = size(lT)
    @cols i j nx ny begin
        @inbounds for k in 1:nk
            lp = lnP_from_lnne(ws.eos, lT[k, j, i], lnne[k, j, i])
            res.lnP[k, j, i] = lp; res.Pgas[k, j, i] = exp(lp)
        end
    end
    nbad = gcount(par, count(!isfinite, res.lnP))
    if nbad > 0
        fill!(res.eos_flags, EOS_OUT_OF_ENVELOPE)
        return fail!(st, :eos_out_of_envelope, nbad, "$nbad levels have a given electron density no EOS state reaches")
    end
    if ws.mode == :column_hse_z
        @inbounds for i in 1:nx, j in 1:ny, k in 1:nk
            res.z[k, j, i] = ws.axis[k]
        end
        height_state!(ws, lT)
    else
        τ = exp10.(ws.axis); mu = ws.view.mu
        @cols i j nx ny begin
            @inbounds begin
                res.z[1, j, i] = 0.0
                g0 = τ[1] / exp(state(ws.eos, lT[1, j, i], res.lnP[1, j, i])[3])
                for k in 1:nk-1
                    g1 = τ[k+1] / exp(state(ws.eos, lT[k+1, j, i], res.lnP[k+1, j, i])[3])
                    res.z[k+1, j, i] = res.z[k, j, i] - mu * 0.5 * (g0 + g1) * (log(τ[k+1]) - log(τ[k])); g0 = g1
                end
            end
        end
        PoissonTau.gauge!(par, res.z, ws.axis)
        tau_state!(ws, lT)
    end
    res.ne .= exp.(lnne)
    return st
end

"""Column HSE on the height grid, every owned column independently (threaded); fills lnP, Pgas, ρ, nₑ, χ, τ, z."""
function column_z!(ws::EmbeddedWorkspace, lT, st; rec = nothing)
    par = ws.par; res = ws.res; z = ws.axis
    o = hse_opts(ws.column, ws.g)
    nk, ny, nx = size(lT)
    ncol = ny * nx
    # per-column flags, substep counts and τ top closures: workspace buffers
    cst, nsub, ttm = get!(() -> (zeros(UInt8, ny, nx), zeros(Int16, ny, nx), zeros(UInt8, ny, nx)), ws.cache,
                          :column_z_flags)::Tuple{Matrix{UInt8},Matrix{Int16},Matrix{UInt8}}
    fill!(cst, 0); fill!(nsub, 0); fill!(ttm, 0)
    nchunk = min(ncol, 8 * Threads.nthreads())
    bar = Progress(ncol; desc = "Column HSE, height grid (this rank's columns) ", dt = 10, output = stdout,
                   enabled = ws.progress)
    # compiled here rather than by the threads at once (see `hse_columns!`)
    ncol > 0 && precompile(Core.kwcall, (typeof((tape = rec === nothing ? nothing : rec.rk4[1, 1],)), typeof(hse_column!),
                                         Vector{Float64}, Vector{Float64}, typeof(@view(lT[:, 1, 1])), typeof(z),
                                         typeof(ws.eos), typeof(o)))
    ncol > 0 && precompile(column_state!, (Vector{Float64}, Vector{Float64}, Vector{Float64}, Vector{Float64}, Vector{Float64},
                                           Vector{UInt8}, typeof(@view(lT[:, 1, 1])), Vector{Float64}, typeof(z), Int,
                                           typeof(ws.eos), typeof(o)))
    T = Tuple{Vector{Float64},Vector{Float64},Vector{Float64},Vector{Float64},Vector{Float64},Vector{Float64},Vector{Float64},
              Vector{UInt8}}
    pool = scratch_pool!(ws, :column_z, T, () -> (zeros(nk), zeros(nk), zeros(nk), zeros(nk), zeros(nk), zeros(nk), zeros(nk),
                                                  zeros(UInt8, nk)))       # one item per chunk (nchunk = the pool's)
    Threads.@threads :static for ch in 1:nchunk
        u, m, chi, tau, Pc, rc, nc, sc = pool.items[ch]
        for c in ch:nchunk:ncol
            ws.progress && next!(bar)                     # (a disabled bar still allocates per call)
            j = (c - 1) % ny + 1
            i = (c - 1) ÷ ny + 1
            X = @view lT[:, j, i]
            fill!(u, NaN); fill!(m, NaN)
            fl, nmax, ak = hse_column!(u, m, X, z, ws.eos, o; tape = rec === nothing ? nothing : rec.rk4[j, i])
            cst[j, i] = fl; nsub[j, i] = nmax
            if fl & COL_EOS_FAIL != 0
                @views res.lnP[:, j, i] .= NaN; res.Pgas[:, j, i] .= NaN; res.rho[:, j, i] .= NaN
                @views res.ne[:, j, i] .= NaN; res.chi500[:, j, i] .= NaN; res.tau500[:, j, i] .= NaN
                @views res.logtau500[:, j, i] .= NaN; res.eos_flags[:, j, i] .= EOS_OUT_OF_ENVELOPE
                res.z_tau1[j, i] = NaN
                continue
            end
            ttm[j, i], res.z_tau1[j, i] = column_state!(Pc, rc, nc, chi, tau, sc, X, u, z, ak, ws.eos, o)
            @inbounds for k in 1:nk
                res.lnP[k, j, i] = u[k]; res.Pgas[k, j, i] = Pc[k]; res.rho[k, j, i] = rc[k]; res.ne[k, j, i] = nc[k]
                res.chi500[k, j, i] = chi[k]; res.tau500[k, j, i] = tau[k]; res.logtau500[k, j, i] = log10(tau[k])
                res.eos_flags[k, j, i] = sc[k]
            end
        end
    end
    finish!(bar)
    @inbounds for i in 1:nx, j in 1:ny, k in 1:nk
        res.z[k, j, i] = z[k]
    end
    nfail = gcount(par, count(f -> f & COL_EOS_FAIL != 0, cst))
    nfail == 0 && inclined_state!(ws, ttm)
    st.stats["columns_eos_failed"] = nfail
    st.stats["columns_rk_refined"] = gcount(par, count(f -> f & COL_RK_REFINED != 0, cst))
    st.stats["columns_rk_tol_not_met"] = gcount(par, count(f -> f & COL_RK_TOL_NOT_MET != 0, cst))
    st.stats["max_substeps"] = Int(gmax(par, Float64(maximum(nsub))))
    st.stats["tau_exp_tail_columns"] = gcount(par, count(==(TAU_EXP_TAIL), ttm))
    st.stats["tau_half_cell_columns"] = gcount(par, count(==(TAU_HALF_CELL), ttm))
    nfail > 0 && fail!(st, :eos_out_of_envelope, nfail, "$nfail columns of the height-grid column HSE left the EOS table")
    return st
end

"""ρ, nₑ, χ₅₀₀, EOS flags, τ₅₀₀ and z(τ = 1) of every owned column from (ln T, P) on the height grid (one `state` call
per node, as `PoissonZ.tau_columns`)."""
function height_state!(ws::EmbeddedWorkspace, lT)
    res = ws.res; z = ws.axis; o = ws.column
    nk, ny, nx = size(lT)
    @cols i j nx ny begin
        chi = zeros(nk); tc = zeros(nk)
    end begin
        @inbounds begin
            for k in 1:nk
                r, n, c, s = state(ws.eos, lT[k, j, i], log(res.Pgas[k, j, i]))
                res.rho[k, j, i] = exp(r); res.ne[k, j, i] = exp(n); chi[k] = exp(c)
                res.chi500[k, j, i] = chi[k]; res.eos_flags[k, j, i] = s
            end
            tau_column!(tc, chi, z; top = o.tau_top, H_max = o.H_max, mu = o.mu)
            for k in 1:nk
                res.tau500[k, j, i] = tc[k]; res.logtau500[k, j, i] = log10(tc[k])
            end
            res.z_tau1[j, i] = z_tau1(tc, z)
        end
    end
    inclined_state!(ws, zeros(UInt8, ny, nx))
end

"""Height modes, inclined view: τ₅₀₀ along the slanted rays (ViewTau.jl) replaces the vertical-column τ; z_tau1 and the
top-closure methods `ttm` are then those of the rays through each footprint. No-op for vertical columns."""
function inclined_state!(ws::EmbeddedWorkspace, ttm)
    t = slant(ws.view)
    t == (0.0, 0.0) && return
    res = ws.res; o = ws.column
    inclined_tau!(res.tau500, res.z_tau1, ttm, ws.par, res.chi500, ws.axis, ws.dx, ws.dy, ws.view.mu, t;
                  top = o.tau_top, H_max = o.H_max)
    res.logtau500 .= log10.(res.tau500)
end

"""Poisson step on the height grid from the column-HSE start in ws.res."""
function poisson_z!(ws::EmbeddedWorkspace, lT, bx, by, bz, st)
    par = ws.par; res = ws.res; o = ws.poisson; z = ws.axis
    Lx, Ly, Lz = PoissonZ.lorentz(par, bx, by, bz, z, ws.dx, ws.dy)
    sol = PoissonZ.solve_pressure(par, ws.eos, ws.g, lT, Lx, Ly, Lz, res.Pgas_start, z, ws.dx, ws.dy;
                                  zcut = o.z_cut_m, maxouter = o.max_steps, rtol = o.rtol, anchor_w = o.anchor_w,
                                  cg_tol = o.cg_tol, cg_maxit = o.cg_maxit, n_consec = o.n_consec, logf = ws.logf,
                                  S = ws.fft, rms_atol = o.rms_atol, polish = o.polish, layer_scales = ws.layer_scales)
    st.stats["layer_scales"] = (H = sol.H,); st.stats["layer_scales_fixed"] = ws.layer_scales !== nothing
    res.Pgas .= sol.P
    res.lnP .= log.(sol.P)
    st.reason = sol.reason; st.steps = sol.steps; st.phi0 = sol.Φ0; st.phi = sol.Φ; st.rms0 = sol.rms0; st.rms = sol.rms
    st.phi0_zero = sol.phi0_zero; st.gn_decrement = sol.gn_decrement; st.grad_norm = sol.grad_norm
    st.cg_its = sol.cg_its; st.cg_rel = sol.cg_rel
    st.stats["cut_level"] = sol.kc
    o.polish > 0 && (st.stats["polish_steps"] = sol.polish_steps; st.stats["polish_decrement"] = sol.polish_decrement)
    sol.cont_bad > 0 && fail!(st, :continuation_failed, sol.cont_bad,
                              "hydrostatic continuation above z_cut left $(sol.cont_bad) non-finite pressures")
    st.valid && height_state!(ws, lT)
    return st
end

"""ρ, nₑ, χ₅₀₀ and EOS flags on the τ grid; τ and log τ are the native axis (mass axis: computed from the state);
z(τ = 1) by interpolation in log τ."""
function tau_state!(ws::EmbeddedWorkspace, lT)
    mass_mode(ws.mode) || return tau_state_cols!(ws, lT, nothing)
    return tau_state_cols!(ws, lT, PoissonTau.logtau_mass!(buffer!(ws, :logtau), lT, ws.res.lnP, ws.axis, ws.eos))
end
# the columns of `tau_state!`, with log10 τ given (mass axis) or the axis (`lτ = nothing`): one method per case
function tau_state_cols!(ws::EmbeddedWorkspace, lT, lτ)
    res = ws.res; lt = ws.axis
    nk, ny, nx = size(lT)
    @cols i j nx ny begin
        @inbounds begin
            for k in 1:nk
                r, n, c, s = state(ws.eos, lT[k, j, i], res.lnP[k, j, i])
                res.rho[k, j, i] = exp(r); res.ne[k, j, i] = exp(n); res.chi500[k, j, i] = exp(c)
                res.eos_flags[k, j, i] = s
                l = lτ === nothing ? lt[k] : lτ[k, j, i]
                res.logtau500[k, j, i] = l; res.tau500[k, j, i] = exp10(l)
            end
            res.z_tau1[j, i] = PoissonTau.interp_lt(@view(res.z[:, j, i]), lτ === nothing ? lt : @view(lτ[:, j, i]), 0.0)
        end
    end
end

"""Column HSE on the τ or mass grid (aligned on P + B²/2μ₀ if requested, gauged to mean z(τ = 1) = 0)."""
function column_ltau!(ws::EmbeddedWorkspace, lT, bx, by, bz, st; rec = nothing)
    res = ws.res; o = ws.column
    lnP, z, nfailed, Pt, nb, nbad = PoissonTau.column_hse_tau(ws.par, ws.axis, lT, bx, by, bz, ws.eos, ws.g;
                                                              align = o.align, align_reference = o.align_reference,
                                                              progress = ws.progress, mu = ws.view.mu,
                                                              mass = mass_mode(ws.mode), rec = rec, lnP = res.lnP,
                                                              z = res.z, logtau = buffer!(ws, :logtau))
    res.Pgas .= exp.(lnP)
    st.stats["columns_failed"] = nfailed
    st.stats["align_total_pressure_Pa"] = Pt
    st.stats["align_extrapolated_columns"] = nb
    if nbad > 0
        fill!(res.eos_flags, EOS_OUT_OF_ENVELOPE)
        return fail!(st, :eos_out_of_envelope, nfailed,
                     "column HSE in $(mass_mode(ws.mode) ? "m" : "τ") left the EOS table in $nfailed columns ($nbad levels)")
    end
    poisson_mode(ws.mode) || tau_state!(ws, lT)
    return st
end

"""Gauss–Newton solve on the τ or mass grid from the column-HSE start in ws.res (or a warm start on top of it: `warm` =
(ln P on levels k_c…, cut heights) of a previous solution and of its column HSE, PoissonTau.warm_start!; or the
`given` start (lnP, z), in place of the column HSE); gauged afterwards (mean z(τ = 1) = 0)."""
function poisson_ltau!(ws::EmbeddedWorkspace, lT, bx, by, bz, st; warm = nothing, rec = nothing, given = nothing,
                       checkpoint = nothing, resume = nothing)
    par = ws.par; res = ws.res; o = ws.poisson; lt = ws.axis
    u0 = copy(res.lnP); z0 = res.z
    if given !== nothing                                               # ln P on every level, the heights at and above the cut
        u0 .= given.lnP; z0 = copy(given.z)
    elseif warm !== nothing
        z0 = copy(res.z)
        PoissonTau.warm_start!(u0, z0, cut_levels(o, lt, ws.view.mu)[1], warm...)
    end
    rec === nothing || (rec.u_start .= u0; rec.z_start .= z0; rec.z_column .= res.z)   # the state solve_tau starts from
    us = copy(u0); zs = copy(z0)                                       # solve_tau updates its start ln P in place
    kc0 = cut_levels(o, lt, ws.view.mu)[1]
    # :auto resolves to :cut for a recorded solve and with polish (the adjoint, tangent and polish take the cut unknown)
    hr = o.height_reference == :auto && (rec !== nothing || o.polish > 0) ? :cut : PoissonTau.resolve_reference(o.height_reference, kc0)
    st.stats["height_reference"] = String(hr)
    # the operators likewise: :auto is the legacy pair for a recorded solve and with polish (forward only, `option_errors`)
    rec === nothing || (o.vertical_quadrature in (:auto, :trapezoid) && o.horizontal_derivative in (:auto, :tau_surface)) ||
        invalid("vertical_quadrature = simpson4 and horizontal_derivative = common_height are forward only: no record = true")
    old = rec !== nothing || o.polish > 0
    vq = o.vertical_quadrature == :auto && old ? :trapezoid : o.vertical_quadrature
    hd = o.horizontal_derivative == :auto && old ? :tau_surface : o.horizontal_derivative
    st.stats["start"] = resume !== nothing ? "resume" : given !== nothing ? "given" : warm === nothing ? "column_hse" : "previous"
    u, z, Φ0, Φ, steps, kc, info = PoissonTau.solve_tau(par, ws.eos, ws.g, lt, lT, bx, by, bz, u0, z0,
                                                        ws.dx, ws.dy; logtau_cut = los_cut(o, ws.view.mu), max_steps = o.max_steps,
                                                        rtol = o.rtol, n_consec = o.n_consec, cg_maxit = o.cg_maxit,
                                                        stop = o.stop, gn_tol = o.gn_tol, gn_consec = o.gn_consec,
                                                        cg_tol = o.cg_tol, dc_cap = o.dc_cap_m, du_cap = o.du_cap,
                                                        lm_mu0 = o.lm_mu0, logf = ws.logf, S = ws.fft,
                                                        rms_atol = o.rms_atol, mu = ws.view.mu, slant = slant(ws.view),
                                                        lm = o.lm, forcing = o.forcing, cg_cap = o.cg_cap, eta_min = o.eta_min,
                                                        eta_max = o.eta_max, precond = o.precond, klow = o.klow, damping = o.damping,
                                                        qual_maxit = o.qual_maxit, horiz_weight = o.horiz_weight,
                                                        lnp_bound = o.lnp_bound, cut_dlnp = o.cut_dlnp,
                                                        mass = mass_mode(ws.mode), layer_scales = ws.layer_scales,
                                                        height_reference = hr, balance_model = o.balance_model,
                                                        suppress_beta_star = o.suppress_beta_star, aniso_p = o.aniso_p,
                                                        aniso_beta_star = o.aniso_beta_star, aniso_eps = o.aniso_eps,
                                                        beta_update = o.beta_update, checkpoint = checkpoint, resume = resume,
                                                        given_anchor = given !== nothing, reliability = o.reliability,
                                                        reliability_logtau_c = o.reliability_logtau_c,
                                                        reliability_p = o.reliability_p, reliability_min = o.reliability_min,
                                                        vertical_quadrature = vq, horizontal_derivative = hd,
                                                        step_control = o.step_control == :auto && old ? :cap : o.step_control)
    if info.weights !== nothing
        st.stats["layer_scales"] = (H = info.weights.H, dz = info.weights.dz)
        st.stats["layer_scales_fixed"] = ws.layer_scales !== nothing
    end
    if info.reason == :eos_out_of_envelope
        fill!(res.eos_flags, EOS_OUT_OF_ENVELOPE)
        return fail!(st, :eos_out_of_envelope, 1, "the Poisson start state on the $(mass_mode(ws.mode) ? "mass" : "τ") grid lies outside the EOS table")
    end
    if o.polish > 0 && steps > 0                                      # to the stationary point the adjoint differentiates
        pre = o.precond == :switch ? :block : o.precond
        pp, c0 = PoissonTau.tp_setup(par, ws.eos, ws.g, lt, lT, bx, by, bz, zs, ws.dx, ws.dy; logtau_cut = los_cut(o, ws.view.mu),
                                     S = ws.fft, mu = ws.view.mu, slant = slant(ws.view), precond = pre, klow = o.klow,
                                     mass = mass_mode(ws.mode))
        PoissonTau.evaluate!(pp, us, c0); PoissonTau.tp_weights!(pp, ws.g, ws.dx; scales = ws.layer_scales)
        c = z[kc, :, :]
        st.stats["polish_steps"], st.stats["polish_decrement"] = PoissonTau.tau_newton_polish!(pp, u, c; steps = o.polish)
        z = copy(pp.z); Φ = PoissonTau.evaluate!(pp, u, c)[1]
    end
    st.stats["gauge_shift_m"] = PoissonTau.gauge!(par, z, lt, mass_mode(ws.mode) ? PoissonTau.logtau_mass(lT, u, lt, ws.eos) : nothing)
    res.lnP .= u; res.z .= z; res.Pgas .= exp.(u)
    st.reason = info.reason; st.steps = steps; st.phi0 = Φ0; st.phi = Φ; st.rms0 = info.rms0; st.rms = info.rms
    st.phi0_zero = info.phi0_zero; st.gn_decrement = info.gn_decrement; st.grad_norm = info.grad_norm
    st.cg_its = info.cg_its; st.cg_rel = info.cg_rel; st.lm_mu = info.lm_mu
    st.stats["cut_level"] = kc
    st.stats["work"] = Dict{String,Any}(String(k) => v for (k, v) in pairs(info.work))   # products, CG iterations, seconds
    st.stats["roundoff"] = String(info.roundoff); st.stats["phi_floor"] = info.phi_floor
    st.stats["gn_decrement_source"] = String(info.gn_decrement_source)   # where the gn_decrement estimate comes from
    info.work.cg_abnormal > 0 && push!(st.messages, "$(info.work.cg_abnormal) abnormal CG exits (breakdown or non-finite)")
    if info.stop_check !== nothing                                     # the last stop qualification (PoissonTau.qualify_stop)
        q = info.stop_check
        st.stats["stop_check"] = Dict{String,Any}("outcome" => String(q.outcome), "step" => q.step, "lower" => q.lower,
                                                  "upper" => q.upper, "gn_tol" => q.gn_tol, "pred" => q.pred,
                                                  "cg_its" => q.its, "true_rel" => q.true_rel, "at_returned_state" => q.step == steps,
                                                  "precond" => String(q.precond))
        info.reason == :unresolved &&
            push!(st.messages, @sprintf("stop unresolved: regularised decrement in [%.2e, %.2e] straddles %.0e after %d CG products (step %d)",
                                        q.lower, q.upper, q.gn_tol, q.its, q.step))
    end
    tau_state!(ws, lT)
    return st
end

"""Validity of the returned fields (global counts; every rank reaches the same verdict)."""
function check_fields!(ws::EmbeddedWorkspace, st)
    par = ws.par; res = ws.res
    neos = gcount(par, count(f -> f & EOS_OUT_OF_ENVELOPE != 0, res.eos_flags))
    st.eos_violations = neos
    neos > 0 && return fail!(st, :eos_out_of_envelope, neos, "$neos nodes outside the EOS table")
    nnf = gcount(par, sum(count(!isfinite, a) for a in (res.Pgas, res.rho, res.ne, res.chi500, res.tau500, res.z)))
    nnf > 0 && return fail!(st, :nonfinite, nnf, "$nnf non-finite values in the returned fields")
    nnp = gcount(par, count(<=(0), res.Pgas) + count(<=(0), res.rho) + count(<=(0), res.chi500))
    nnp > 0 && return fail!(st, :nonpositive, nnp, "$nnp non-positive pressures, densities or opacities")
    nk, ny, nx = size(res.z)
    nfold = 0; ncoll = 0
    vertical_tau = !height_mode(ws.mode) || slant(ws.view) == (0.0, 0.0)  # inclined: τ_LOS need not grow down a grid column
    # On the τ and mass axes z is integrated with steps of one sign (Eq. 1), so it cannot rise; a layer can still lose its
    # thickness in Float64 when μτ Δln τ/χ falls below the round-off of z (an extreme ln P: χ, ρ orders of magnitude up).
    # Equal heights (collapsed) and rising heights or τ (folded) are reported apart.
    @inbounds for i in 1:nx, j in 1:ny
        fold = false; coll = false
        for k in 1:nk-1
            dz = res.z[k+1, j, i] - res.z[k, j, i]
            (dz > 0 || (vertical_tau && !(res.tau500[k+1, j, i] > res.tau500[k, j, i]))) && (fold = true)
            dz == 0 && (coll = true)
        end
        fold && (nfold += 1); coll && !fold && (ncoll += 1)
    end
    nfold = gcount(par, nfold); ncoll = gcount(par, ncoll)
    nfold > 0 && return fail!(st, :folded, nfold, "$nfold columns where z rises or τ does not increase downwards")
    ncoll > 0 && return fail!(st, :collapsed, ncoll,
                              "$ncoll columns with a layer of zero thickness (Δz below the round-off of z; extreme ln P)")
    return st
end

# Adjoint of the embedded equilibrium (HSEMHS-Scripts/design/adjoint): cotangents of the outputs of a recorded `solve_embedded!` pulled
# back to its inputs (ln T, B), for every embedded mode. Column modes: the exact derivative of the recorded computation
# with its discrete choices frozen (A1); Poisson modes: the implicit-function derivative at the returned state (A3).
#
#     res = solve_embedded!(ws, lnT, Bx, By, Bz; record = true)
#     bar = EquilibriumCotangent(ws); bar.rho .= …                    # any subset of the outputs
#     adj = adjoint_embedded!(ws, bar)                                # collective; adj.lnT, adj.Bx, adj.By, adj.Bz

"""
Cotangents of the outputs of one solve on this rank's slab, (vertical, y, x): `Pgas` [Pa⁻¹ of the caller's scalar],
`lnP`, `rho`, `ne`, `chi500`, `tau500`, `logtau500`, `z`. Fields left at zero do not contribute. Outputs that are constant
in a mode (z on the height grid, log τ on the τ axis, ln P on the mass axis) may carry any cotangent; it has no effect.
"""
mutable struct EquilibriumCotangent
    Pgas::Array{Float64,3}
    lnP::Array{Float64,3}
    rho::Array{Float64,3}
    ne::Array{Float64,3}
    chi500::Array{Float64,3}
    tau500::Array{Float64,3}
    logtau500::Array{Float64,3}
    z::Array{Float64,3}
end
const COTANGENT_FIELDS = (:Pgas, :lnP, :rho, :ne, :chi500, :tau500, :logtau500, :z)

"""Zero cotangents on the workspace's slab."""
function EquilibriumCotangent(ws::EmbeddedWorkspace)
    s = (length(ws.axis), ws.par.block.ny, ws.par.block.nx)
    return EquilibriumCotangent((zeros(s) for _ in COTANGENT_FIELDS)...)
end

"""
Result of `adjoint_embedded!`: the cotangents of ln T and of the cell-centred B on this rank's slab (vertical, y, x) and
`status` (:exact for the column modes; :stationary or :not_stationary for the Poisson modes), with details in `info`.
"""
struct EquilibriumAdjoint
    lnT::Array{Float64,3}
    Bx::Array{Float64,3}
    By::Array{Float64,3}
    Bz::Array{Float64,3}
    status::Symbol
    info::Dict{String,Any}
end

# ---- record --------------------------------------------------------------------------------------------------------

"""The per-column tapes and buffers a recorded solve fills (Embedded.jl passes it to the column stages)."""
function new_record(ws::EmbeddedWorkspace)
    b = ws.par.block; s = (length(ws.axis), b.ny, b.nx)
    if height_mode(ws.mode)
        return (rk4 = [RK4Tape() for _ in 1:b.ny, _ in 1:b.nx],)
    end
    return (tapes = [PoissonTau.HeunTape() for _ in 1:b.ny, _ in 1:b.nx], z_col = zeros(s), z_al = zeros(s),
            u_start = zeros(s), z_start = zeros(s), z_column = zeros(s), align_ref = Ref(NaN))
end

"""
The record buffers of the workspace (`new_record`), made on the first recorded solve and reused: any solve ends the
previous record, so its tapes (emptied by each column, keeping their capacity) and arrays are free for the next one.
"""
function record_buffers!(ws::EmbeddedWorkspace)
    r = get(ws.cache, :record, nothing)
    r === nothing && (r = new_record(ws); ws.cache[:record] = r)
    return r
end

"""Copy the fields of result `src` into `dst` (same shapes); the status is shared (each solve makes a new one)."""
function copy_result!(dst::EquilibriumResult, src::EquilibriumResult)
    copyto!(dst.lnP, src.lnP); copyto!(dst.Pgas, src.Pgas); copyto!(dst.rho, src.rho); copyto!(dst.ne, src.ne)
    copyto!(dst.chi500, src.chi500); copyto!(dst.tau500, src.tau500); copyto!(dst.logtau500, src.logtau500)
    copyto!(dst.z, src.z); copyto!(dst.z_tau1, src.z_tau1); copyto!(dst.eos_flags, src.eos_flags)
    copyto!(dst.Pgas_start, src.Pgas_start); dst.status = src.status
    return dst
end

"""
The record of a finished solve: inputs, a copy of the result and the stage tapes, in workspace buffers (the record ends
at the next solve, which is the only writer of these buffers). ln T is the solve's own copy (`solve_embedded!`).
"""
function finish_record!(ws::EmbeddedWorkspace, rec, lT, bx, by, bz)
    res = get(ws.cache, :record_res, nothing)
    if res === nothing
        res = EquilibriumResult(size(ws.res.lnP)...); ws.cache[:record_res] = res
    end
    return (ne_given = false, valid = ws.res.status.valid, mode = ws.mode, lnT = lT, Bx = copyto!(buffer!(ws, :record_Bx), bx),
            By = copyto!(buffer!(ws, :record_By), by), Bz = copyto!(buffer!(ws, :record_Bz), bz),
            res = copy_result!(res, ws.res), rec = rec)
end

# ---- the adjoint -----------------------------------------------------------------------------------------------------

"""
    adjoint_embedded!(ws, bar; out = nothing) -> EquilibriumAdjoint

Collective. The cotangents of ln T and B of the last solve on `ws`, which must have been `solve_embedded!(...; record =
true)` and valid, for the output cotangents `bar` (an `EquilibriumCotangent` on this rank's slab). The workspace and its
record are not changed, so several cotangents can be pulled back through one solve. `out`: an `EquilibriumAdjoint` of an
earlier call whose arrays receive the cotangents (overwritten), instead of new arrays.

The Poisson modes differentiate the stationary point of Φ (the implicit-function theorem). A solve that stopped short of
it (the default `polish = 0` usually does) has no such derivative, and an abnormal exit of the adjoint's own linear solve
(an indefinite Hessian, an iteration limit far from the tolerance) means the same. The status is then :not_stationary, and
`on_not_stationary` decides: `:error` (default) refuses, since the cotangents would be wrong (errors of order one, signs
included, on the test fixtures); `:warn` returns them with a warning, `:ignore` silently (diagnostics only). Set
`polish ≥ 3` in the Poisson options of a solve whose adjoint is wanted. The Poisson τ options that change the objective
(`horiz_weight ≠ 1`, `lnp_bound`, `cut_dlnp`, `balance_model ≠ :legacy`) are refused: the adjoint differentiates Φ without
them; so is `height_reference = :tau1` (the adjoint's unknowns are those of the cut; :auto records with the cut).
"""
function adjoint_embedded!(ws::EmbeddedWorkspace, bar::EquilibriumCotangent; on_not_stationary::Symbol = :error,
                           out::Union{Nothing,EquilibriumAdjoint} = nothing, kw...)
    t0 = time()
    shp = (length(ws.axis), ws.par.block.ny, ws.par.block.nx)
    on_not_stationary in (:error, :warn, :ignore) ||
        invalid("on_not_stationary must be :error, :warn or :ignore, got :$on_not_stationary")
    agree(ws.par.comm, "adjoint_embedded!($(ws.mode))") do
        ws.tape === nothing && invalid("no recorded solve on this workspace: call solve_embedded!(...; record = true) first " *
                                       "(any later solve ends the record)")
        ws.tape.ne_given && invalid("the last solve had a given electron density (lnne): it is forward only and has no adjoint")
        ws.tape.valid || invalid("the recorded solve is not valid ($(ws.tape.res.status.reason)); there is nothing to differentiate")
        if gn_mode(ws.mode)
            o = ws.poisson isa PoissonMassOptions ? ws.poisson.opts : ws.poisson
            changed = [n for (n, on) in (("horiz_weight", o.horiz_weight != 1), ("lnp_bound", o.lnp_bound > 0),
                                         ("cut_dlnp", o.cut_dlnp != 0), ("balance_model = $(o.balance_model)", o.balance_model != :legacy)) if on]
            isempty(changed) || invalid("the recorded solve used $(join(changed, ", ")), which change the objective the " *
                                        "adjoint differentiates; it has no adjoint")
            o.height_reference in (:cut, :auto) || invalid("the recorded solve used height_reference = $(o.height_reference); the " *
                                                  "adjoint takes the cut height as the unknown (height_reference = :cut)")
        end
        for nm in COTANGENT_FIELDS
            a = getfield(bar, nm)
            size(a) == shp || invalid("cotangent $nm has size $(size(a)); this rank's slab is $shp (vertical, y, x)")
            all(isfinite, a) || invalid("cotangent $nm has non-finite values")
        end
        out === nothing || all(a -> size(a) == shp, (out.lnT, out.Bx, out.By, out.Bz)) ||
            invalid("out has arrays of another size than this rank's slab $shp")
        nothing
    end
    X̄, B̄ = out === nothing ? (zeros(shp), (zeros(shp), zeros(shp), zeros(shp))) :
           (fill!(out.lnT, 0.0), (fill!(out.Bx, 0.0), fill!(out.By, 0.0), fill!(out.Bz, 0.0)))
    info = Dict{String,Any}()
    status = if ws.mode in (:column_hse_ltau, :column_hse_logm)
        column_tau_adjoint!(X̄, B̄, ws, bar); :exact
    elseif ws.mode == :column_hse_z
        column_z_adjoint!(X̄, ws, bar); :exact
    else
        poisson_adjoint!(X̄, B̄, ws, bar, info; kw...)
    end
    info["seconds"] = time() - t0
    if status === :not_stationary && on_not_stationary !== :ignore
        msg = "adjoint_embedded!($(ws.mode)): the recorded solve is not at the stationary point the adjoint differentiates " *
              "($(get(info, "stationarity", "not assessed")), adjoint CG $(get(info, "cg_flag", "-")) at " *
              "$(get(info, "cg_rel", NaN))); its cotangents would be wrong. Solve with polish ≥ 3 in the Poisson options"
        on_not_stationary === :error ? invalid(msg) : @warn(msg)
    end
    return EquilibriumAdjoint(X̄, B̄..., status, info)
end

"""Pointwise pull-back of the state outputs (P, ln P, ρ, nₑ, χ₅₀₀) at (X, u) into (X̄, ū); returns χ's (X, u) partials."""
function state_vjp!(X̄, ū, bar, lT, lnP, eos; chibar = nothing)
    Threads.@threads for idx in eachindex(lT)
        @inbounds begin
            r, n, c, rX, rY, nX, nY, cX, cY, _ = state_d(eos, lT[idx], lnP[idx])
            ρb = bar.rho[idx] * exp(r); nb = bar.ne[idx] * exp(n)
            χb = bar.chi500[idx] * exp(c) + (chibar === nothing ? 0.0 : chibar[idx] * exp(c))
            ū[idx] += bar.Pgas[idx] * exp(lnP[idx]) + bar.lnP[idx] + ρb * rY + nb * nY + χb * cY
            X̄[idx] += ρb * rX + nb * nX + χb * cX
        end
    end
end

"""Column HSE on the τ or mass axis: outputs → (ln P, z) → alignment → columns (HSEMHS-Scripts/design/adjoint/02)."""
function column_tau_adjoint!(X̄, B̄, ws::EmbeddedWorkspace, bar)
    t = ws.tape; res = t.res; lT = t.lnT
    ū = fill!(buffer!(ws, :adj_u), 0.0)
    state_vjp!(X̄, ū, bar, lT, res.lnP, ws.eos)
    l̄ = mass_mode(ws.mode) ? (buffer!(ws, :adj_l) .= bar.logtau500 .+ bar.tau500 .* res.tau500 .* log(10.0)) : nothing
    return column_tau_core!(X̄, B̄, ws, ū, copyto!(buffer!(ws, :adj_z), bar.z), res.lnP; l̄ = l̄)
end

"""
The column HSE of the recorded solve pulled back from the cotangents of its ln P (ū) and of its gauged heights (z̄), and on
the mass axis of the log10 τ the gauge used (l̄): gauge → alignment → Heun columns. `lnP` is the column's ln P (the start
of a Poisson solve). ū and z̄ are consumed.
"""
function column_tau_core!(X̄, B̄, ws::EmbeddedWorkspace, ū, z̄, lnP; l̄ = nothing)
    t = ws.tape; rec = t.rec; lT = t.lnT; par = ws.par; mass = mass_mode(ws.mode)
    nk, ny, nx = size(lT)
    if mass
        l̄ === nothing && (l̄ = fill!(buffer!(ws, :adj_l), 0.0))
        PoissonTau.gauge_vjp!(par, z̄, rec.z_al, ws.axis, PoissonTau.logtau_mass!(buffer!(ws, :logtau), lT, lnP, ws.axis, ws.eos), l̄)
        lpool = scratch_pool!(ws, :logtau_vjp, NTuple{6,Vector{Float64}}, () -> ntuple(_ -> zeros(nk), 6))
        PoissonTau.logtau_mass_vjp!(X̄, ū, l̄, lT, lnP, ws.axis, ws.eos; scratch = () -> take_scratch!(lpool))
    else
        PoissonTau.gauge_vjp!(par, z̄, rec.z_al, ws.axis)
    end
    ws.column.align == "ptot" && PoissonTau.align_ptot_vjp!(par, z̄, ū, X̄, B̄, rec.z_col, lnP, lT, t.Bx, t.By, t.Bz,
                                                            ws.eos, ws.g; ref = rec.align_ref[])
    mu = ws.view.mu
    T = Tuple{Vector{Float64},Vector{Float64},Vector{Float64},Tuple{Vector{Float64},Vector{Float64}}}
    pool = scratch_pool!(ws, :adjoint_replay, T, () -> (zeros(nk), zeros(nk), zeros(nk), (Float64[], Float64[])))
    presize_replay!(pool, rec.tapes, 4)
    @cols i j nx ny begin
        buf = take_scratch!(pool)                        # per chunk: the replay of hse_tau_vjp!
    end begin
        @inbounds begin
            PoissonTau.hse_tau_vjp!(@view(X̄[:, j, i]), @view(ū[:, j, i]), @view(z̄[:, j, i]), @view(lT[:, j, i]), ws.axis,
                                    ws.eos, ws.g, rec.tapes[j, i]; mu = mu, mass = mass, buf = buf)
        end
    end
    return X̄
end

"""Capacity for the longest recorded column in the substep-state vectors (item[s] of each pool item) of a replay pool, so
that a column longer than its chunk saw before does not grow them."""
function presize_replay!(pool::ScratchPool, tapes, s)
    ns = maximum(t -> length(t.k), tapes; init = 0)
    for it in pool.items
        sizehint!(it[s][1], ns); sizehint!(it[s][2], ns)
    end
    return pool
end

"""The τ-grid problem of the recorded Poisson solve, at its start (weights formed there) and its cut level."""
function tau_problem(ws::EmbeddedWorkspace)
    t = ws.tape; rec = t.rec; o = ws.poisson
    pre = o.precond == :switch ? :block : o.precond
    pr, c0 = PoissonTau.tp_setup(ws.par, ws.eos, ws.g, ws.axis, copy(t.lnT), copy(t.Bx), copy(t.By), copy(t.Bz), rec.z_start,
                                 ws.dx, ws.dy; logtau_cut = los_cut(o, ws.view.mu), S = ws.fft, mu = ws.view.mu,
                                 slant = slant(ws.view), precond = pre, klow = o.klow, mass = mass_mode(ws.mode))
    st = t.res.status
    PoissonTau.evaluate!(pr, rec.u_start, c0)
    PoissonTau.tp_weights!(pr, ws.g, ws.dx; scales = get(st.stats, "layer_scales_fixed", false) ? st.stats["layer_scales"] : nothing)
    return pr, c0
end

"""mhs-poisson-ltau, -logm: outputs → gauge → heights and the stationary region → the fixed part and the weights → the
column-HSE start (HSEMHS-Scripts/design/adjoint/03)."""
function poisson_tau_adjoint!(X̄, B̄, ws, bar, info; cg_tol, cg_maxit, gauss_newton, stationary_tol)
    t = ws.tape; rec = t.rec; res = t.res; lT = t.lnT; par = ws.par; mass = mass_mode(ws.mode)
    st = res.status; kc = st.stats["cut_level"]; nk, ny, nx = size(lT)
    ū = zeros(size(lT))
    state_vjp!(X̄, ū, bar, lT, res.lnP, ws.eos)
    z̄ = copy(bar.z)
    shift = get(st.stats, "gauge_shift_m", 0.0)
    zpre = res.z .+ shift                                          # the heights before the gauge
    if mass
        l̄ = bar.logtau500 .+ bar.tau500 .* res.tau500 .* log(10.0)
        PoissonTau.gauge_vjp!(par, z̄, zpre, ws.axis, res.logtau500, l̄)
        PoissonTau.logtau_mass_vjp!(X̄, ū, l̄, lT, res.lnP, ws.axis, ws.eos)
    else
        PoissonTau.gauge_vjp!(par, z̄, zpre, ws.axis)
    end
    pr, c0 = tau_problem(ws)
    c = zpre[kc, :, :]
    PoissonTau.evaluate!(pr, res.lnP, c)
    cb, zrelb, ub, Xh = PoissonTau.heights_vjp(pr, res.lnP, z̄)           # the heights of the solution
    X̄ .+= Xh; ū .+= ub
    ū0 = zeros(size(lT)); z̄0 = zeros(size(lT))
    xb = PoissonTau.to_slots(pr, cb, ū)
    if start_accepted(st, ws.poisson)                  # the solution is the start
        ū0 .= ū; z̄0[kc, :, :] .+= cb
        @views ū0[kc+1:nk, :, :] .= ū[kc+1:nk, :, :]
    else
        Xb, u0b, zrelb2, Bb, cg = PoissonTau.tau_stationary_vjp(pr, res.lnP, c, xb, rec.u_start, c0; cg_tol = cg_tol,
                                                                cg_maxit = cg_maxit, gauss_newton = gauss_newton,
                                                                fixed_scales = get(st.stats, "layer_scales_fixed", false),
                                                                decrement = recorded_stationarity(ws).decrement)
        X̄ .+= Xb; ū0 .+= u0b; zrelb .+= zrelb2
        for k in 1:3
            B̄[k] .+= Bb[k]
        end
        @views ū0[1:kc, :, :] .+= ū[1:kc, :, :]                        # ln P at and above the cut: the start's
        info["cg_iterations"] = cg.its; info["cg_rel"] = cg.rel; info["cg_flag"] = String(cg.flag)
        info["newton_decrement"] = cg.newton_decrement
        info["stationarity"] = _stationarity_text(recorded_stationarity(ws)); info["null_component"] = cg.null_component
        z̄0[kc, :, :] .+= cg.cnull                                     # the null modes of c are the start's
    end
    # zrel_k = z0_k − z0_kc above the cut (the start's heights)
    @views z̄0[1:kc-1, :, :] .+= zrelb[1:kc-1, :, :]
    @views z̄0[kc, :, :] .-= dropdims(sum(zrelb[1:kc-1, :, :]; dims = 1); dims = 1)
    # the start: the column HSE of this solve (a warm start adds the change of that column to an earlier solution, so
    # its derivative is the column's)
    column_tau_core!(X̄, B̄, ws, ū0, z̄0, log.(res.Pgas_start))
    return stationarity(info, stationary_tol)
end
"""
τ₅₀₀ of the height grid from χ (vertical columns or inclined rays): its adjoint for the cotangent τ̄ of `res.tau500` adds
χ̄ (HSEMHS-Scripts/design/adjoint/01).
"""
function height_tau_vjp!(χ̄, τ̄, ws::EmbeddedWorkspace, chi)
    o = ws.column; z = ws.axis; nk, ny, nx = size(chi)
    t = slant(ws.view)
    if t == (0.0, 0.0)
        pool = scratch_pool!(ws, :height_tau_vjp, Vector{Float64}, () -> zeros(nk))
        @cols i j nx ny begin
            tc = take_scratch!(pool)                     # per chunk
        end begin
            @inbounds begin
                m = tau_column!(tc, @view(chi[:, j, i]), z; top = o.tau_top, H_max = o.H_max, mu = o.mu)
                tau_column_vjp!(@view(χ̄[:, j, i]), @view(τ̄[:, j, i]), @view(chi[:, j, i]), z, m; mu = o.mu)
            end
        end
    else
        ttm = zeros(UInt8, ny, nx)
        inclined_tau!(similar(chi), zeros(ny, nx), ttm, ws.par, chi, z, ws.dx, ws.dy, ws.view.mu, t; top = o.tau_top, H_max = o.H_max)
        inclined_tau_vjp!(χ̄, τ̄, ws.par, chi, z, ws.dx, ws.dy, ws.view.mu, t, ttm)
    end
    return χ̄
end

"""Column HSE on the height grid: outputs (τ through χ) → ln P → columns."""
function column_z_adjoint!(X̄, ws::EmbeddedWorkspace, bar)
    t = ws.tape; rec = t.rec; res = t.res; lT = t.lnT
    nk, ny, nx = size(lT)
    # τ₁ = 0: top = :zero
    τ̄ = buffer!(ws, :adj_tau) .= bar.tau500 .+ ifelse.(bar.logtau500 .== 0, 0.0, bar.logtau500 ./ (res.tau500 .* log(10.0)))
    χ̄ = height_tau_vjp!(fill!(buffer!(ws, :adj_chi), 0.0), τ̄, ws, res.chi500)
    ū = fill!(buffer!(ws, :adj_u), 0.0)
    state_vjp!(X̄, ū, bar, lT, res.lnP, ws.eos; chibar = χ̄)     # the state at ln P (ln P_ref at the anchor node)
    o = hse_opts(ws.column, ws.g)
    pool = scratch_pool!(ws, :adjoint_rk4, Tuple{Vector{Float64},Vector{Float64}}, () -> (Float64[], Float64[]))
    @cols i j nx ny begin
        buf = take_scratch!(pool)                        # per chunk: the scratch of hse_column_vjp!
    end begin
        @inbounds begin
            hse_column_vjp!(@view(X̄[:, j, i]), @view(ū[:, j, i]), @view(lT[:, j, i]), ws.axis, ws.eos, o, rec.rk4[j, i];
                            u = @view(res.lnP[:, j, i]), buf = buf)      # the recorded ln P (the replay's, bit for bit)
        end
    end
    return X̄
end

"""
:stationary when the returned state is stationary (its undamped Newton decrement, 0 to `tol`; NaN is none) and the adjoint's linear
solve ended normally (converged, or at its iteration limit with a relative residual ≤ 1e-6); else :not_stationary. An
accepted start (`start_accepted`) has no solve and no decrement: :stationary.
"""
function stationarity(info, tol)
    haskey(info, "newton_decrement") || return :stationary
    dec = info["newton_decrement"]
    return isfinite(dec) && 0 <= dec <= tol && cg_accepted(Symbol(info["cg_flag"]), info["cg_rel"]) ? :stationary : :not_stationary
end

"""A derivative's linear solve (`pcg!`) that ended normally: converged, or at its iteration limit with a relative
residual ≤ 1e-6. The abnormal exits (an indefinite Hessian, a preconditioner breakdown, non-finite values) are not."""
cg_accepted(flag::Symbol, rel) = flag in (:converged, :start_within_tol, :zero_rhs) || (flag === :maxit && rel <= 1e-6)

# ---- the recorded stationary problem, shared by the adjoint and the tangent -------------------------------------------
# Built once per record (in `ws.cache`, dropped by `end_record!` at the next solve): the problem at the returned state with
# its Newton operators (exact Hessian products, the preconditioner), and the stationarity assessment of that state.

"""Drops what the workspace keeps of the record (`solve_embedded!`: any solve ends the previous record)."""
function end_record!(ws::EmbeddedWorkspace)
    ws.tape = nothing
    delete!(ws.cache, :record_newton); delete!(ws.cache, :record_stationarity); delete!(ws.cache, :record_scales)
    return ws
end

"""The height-grid problem of the recorded mhs-poisson-z solve (`zprob` at its start, weights formed there): returns it
and the start ln P of the solved region."""
function z_problem(ws::EmbeddedWorkspace)
    t = ws.tape; res = t.res; o = ws.poisson; st = res.status
    Lx, Ly, Lz = PoissonZ.lorentz(ws.par, t.Bx, t.By, t.Bz, ws.axis, ws.dx, ws.dy)
    pr, u0R, _, _, _ = PoissonZ.zprob(ws.par, ws.eos, ws.g, t.lnT, Lx, Ly, Lz, res.Pgas_start, ws.axis, ws.dx, ws.dy;
                                     zcut = o.z_cut_m, anchor_w = o.anchor_w, S = ws.fft,
                                     layer_scales = get(st.stats, "layer_scales_fixed", false) ? st.stats["layer_scales"] : nothing)
    return pr, u0R
end

"""
The recorded Poisson solve's stationary problem at its returned state and its exact Newton operators (collective; once
per record): `(pr, op, u, c)` with `c` the cut heights (τ and mass axes; `nothing` on the height grid) and `u` the state the
operators are formed at (the solved region's ln P on the height grid). Each use restores the problem's state first
(`restore_newton!`), since the Hessian products move it.
"""
function recorded_newton(ws::EmbeddedWorkspace)
    r = get(ws.cache, :record_newton, nothing); r === nothing || return r
    t = ws.tape; res = t.res; st = res.status; kc = st.stats["cut_level"]
    r = if height_mode(ws.mode)
        pr, _ = z_problem(ws); u = res.lnP[kc:end, :, :]
        (pr = pr, op = PoissonZ.newton_ops(pr, u), u = u, c = nothing)
    else
        pr, _ = tau_problem(ws); u = copy(res.lnP); c = (res.z .+ get(st.stats, "gauge_shift_m", 0.0))[kc, :, :]
        PoissonTau.evaluate!(pr, u, c)
        (pr = pr, op = PoissonTau.tau_newton_ops(pr, u, c), u = u, c = c)
    end
    ws.cache[:record_newton] = r
    return r
end

"""Puts the recorded problem back at the state its Newton operators were formed at."""
restore_newton!(r) = r.c === nothing ? PoissonZ.eos!(r.pr, r.pr.q, r.pr.qd, r.pr.ex, r.u) : PoissonTau.evaluate!(r.pr, r.u, r.c)

"""
The Poisson solve ended converged without a step or a polish step: its start (the column HSE) is the solution. A first step
that failed (no descent, the EOS domain) also leaves `steps` at 0, but its state solves nothing: it is assessed as any
other returned state.
"""
converged_at_start(st) = st.reason === :converged && st.steps == 0 && get(st.stats, "polish_steps", 0) == 0
"""
The start was accepted within `rms_atol`: the solver returns it for neighbouring inputs too, so the solution's derivative
is the start's. A start that is an equilibrium to round-off (or exactly) is not such a case: a neighbouring input makes
the solver step, and the derivative is the implicit function's at the start.
"""
start_accepted(st, o) = converged_at_start(st) && o.rms_atol > 0 && st.rms0 <= o.rms_atol

"""
The stationarity assessment of the recorded Poisson solve's returned state (collective; once per record, shared by the
adjoint and the tangent): `PoissonZ.newton_decrement`'s undamped Newton decrement with the outcome of the solve it comes
from, kept together. The decrement is NaN when that solve ended abnormally, which `stationarity` does not accept. A
solve converged at its start needs no assessment (`converged_at_start`: stationary, a flag of that name).
"""
function recorded_stationarity(ws::EmbeddedWorkspace)
    a = get(ws.cache, :record_stationarity, nothing); a === nothing || return a
    st = ws.tape.res.status
    a = if converged_at_start(st)
        (decrement = 0.0, accepted = true, flag = :converged_at_start, its = 0, rel = 0.0, phi = NaN)
    else
        r = recorded_newton(ws); restore_newton!(r); pr = r.pr
        if r.c === nothing
            u = r.u; G = similar(u); Rx, Ry, Rz = similar(u), similar(u), zeros(pr.n - 1, pr.ny, pr.nx)
            PoissonZ.gradphi!(G, pr, u, Rx, Ry, Rz); Φ = PoissonZ.phi(pr, Rx, Ry, Rz)
        else
            G = r.op.grad(r.u, r.c); Φ = PoissonTau.evaluate!(pr, r.u, r.c)[1]
        end
        a = PoissonZ.newton_decrement(r.op, ws.par, pr, G, Φ)
        restore_newton!(r)
        a
    end
    ws.cache[:record_stationarity] = a
    return a
end
"""What `recorded_stationarity` found, for a message."""
_stationarity_text(a) = a.accepted ? "Newton decrement $(a.decrement)" :
    "no Newton decrement: its solve ended with $(a.flag) at relative residual $(a.rel) after $(a.its) iterations"

"""
Poisson modes: the column-HSE start, the implicit-function adjoint of the solved region and the fixed part (HSEMHS-Scripts/design/adjoint/03).
Keywords: `cg_tol` (1e-8), `cg_maxit` (1000) of the adjoint solve, `gauss_newton` (false), `stationary_tol` (1e-6: the
largest undamped Newton decrement ½ GᵀΔ/Φ of the returned state reported as :stationary).
"""
function poisson_adjoint!(X̄, B̄, ws, bar, info; cg_tol = 1e-8, cg_maxit = 1000, gauss_newton = false, stationary_tol = 1e-6)
    f = ws.mode == :mhs_poisson_z ? poisson_z_adjoint! : poisson_tau_adjoint!
    return f(X̄, B̄, ws, bar, info; cg_tol = cg_tol, cg_maxit = cg_maxit, gauss_newton = gauss_newton,
             stationary_tol = stationary_tol)
end

"""mhs-poisson-z: outputs → continuation above z_cut → the stationary region (bordered by the anchor) → B through J×B and
the start → the column-HSE adjoint of the start."""
function poisson_z_adjoint!(X̄, B̄, ws, bar, info; cg_tol, cg_maxit, gauss_newton, stationary_tol)
    t = ws.tape; rec = t.rec; res = t.res; lT = t.lnT; o = ws.poisson; z = ws.axis; par = ws.par
    nk, ny, nx = size(lT)
    st = res.status
    τ̄ = bar.tau500 .+ ifelse.(bar.logtau500 .== 0, 0.0, bar.logtau500 ./ (res.tau500 .* log(10.0)))
    χ̄ = height_tau_vjp!(zeros(size(lT)), τ̄, ws, res.chi500)
    ū = zeros(size(lT))
    state_vjp!(X̄, ū, bar, lT, res.lnP, ws.eos; chibar = χ̄)
    ū0 = zeros(size(lT))                                              # cotangent of the column-HSE start ln P
    kc = st.stats["cut_level"]; R = kc:nk
    PoissonZ.continuation_vjp!(X̄, ū, lT, res.lnP, z, ws.eos, ws.g, kc)   # above z_cut: integrated from u at kc
    if start_accepted(st, ws.poisson)                 # the start as it is below the cut (unpolished)
        ū0[R, :, :] .+= ū[R, :, :]
    else
        fixed = get(st.stats, "layer_scales_fixed", false)
        dec = recorded_stationarity(ws).decrement
        pr, u0R = z_problem(ws)
        Xb, Lxb, Lyb, Lzb, u0b, cg = PoissonZ.stationary_vjp(pr, res.lnP[R, :, :], u0R, ū[R, :, :]; cg_tol = cg_tol,
                                                            cg_maxit = cg_maxit, gauss_newton = gauss_newton,
                                                            fixed_scales = fixed, decrement = dec)
        X̄[R, :, :] .+= Xb
        ū0[R, :, :] .+= u0b
        L̄ = (zeros(size(lT)), zeros(size(lT)), zeros(size(lT)))
        L̄[1][R, :, :] .= Lxb; L̄[2][R, :, :] .= Lyb; L̄[3][R, :, :] .= Lzb
        PoissonZ.lorentz_vjp!(B̄, par, L̄..., t.Bx, t.By, t.Bz, z, ws.dx, ws.dy)
        info["cg_iterations"] = cg.its; info["cg_rel"] = cg.rel; info["cg_flag"] = String(cg.flag)
        info["anchor_multiplier"] = cg.kappa; info["newton_decrement"] = cg.newton_decrement
        info["stationarity"] = _stationarity_text(recorded_stationarity(ws))
    end
    oo = hse_opts(ws.column, ws.g)
    lnP0 = log.(res.Pgas_start)                                       # the column-HSE start (to rounding)
    @cols i j nx ny begin
        @inbounds begin
            hse_column_vjp!(@view(X̄[:, j, i]), @view(ū0[:, j, i]), @view(lT[:, j, i]), z, ws.eos, oo, rec.rk4[j, i];
                            u = @view(lnP0[:, j, i]))
        end
    end
    return stationarity(info, stationary_tol)
end

# Adjoint of the embedded equilibrium (HSEMHS-Scripts/design/adjoint): the building blocks against central differences, then every mode
# end to end by the dot-product check of adjoint_helpers.jl (single rank here; mpi/mpi_adjoint.jl on 2 and 3 ranks).

@isdefined(adjoint_dot_error) || include("adjoint_helpers.jl")

"""
Relative error of a central-difference directional derivative against an adjoint pairing: the best over `hs` of the plain
difference and of its Richardson extrapolation with h/2 (fourth order).
"""
function fd_pair_error(f, x, dx, ybar, rhs; hs = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7))
    D(h) = sum(ybar .* (f(x .+ h .* dx) .- f(x .- h .* dx))) / (2h)
    rel(l) = abs(l - rhs) / max(abs(l), abs(rhs), 1e-300)
    best = Inf
    for h in hs
        d1 = D(h); d2 = D(h / 2)
        best = min(best, rel(d1), rel(d2), rel((4d2 - d1) / 3))
    end
    return best
end

# ADJ_GROUP = units | cases | all (default) and ADJ_CASES (a regex on the case names) split the run, so that groups can
# go to different hosts.
const ADJ_GROUP = get(ENV, "ADJ_GROUP", "all")
const ADJ_CASES = Regex(get(ENV, "ADJ_CASES", ".*"))

@testset "equilibrium adjoint" begin
    comm = MPI.COMM_WORLD
    tab = H.load_table(ETABLE)
    rng = MersenneTwister(7)
  if ADJ_GROUP in ("units", "all")

    @testset "EOS: state_d is the derivative of state" begin
        fx = load_tau_fixture("11x12", Colon())
        ws = H.prepare_embedded(comm, :column_hse_ltau; axis = fx.lt, x = fx.x, y = fx.y, eos = tab, g = 274.0,
                                column = H.ColumnTauOptions(align = "none"))
        r = H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz)
        worst = 0.0
        for _ in 1:400
            k, j, i = rand(rng, 1:size(fx.lnT, 1)), rand(rng, 1:size(fx.lnT, 2)), rand(rng, 1:size(fx.lnT, 3))
            X = fx.lnT[k, j, i]; Y = r.lnP[k, j, i]
            d = H.state_d(tab, X, Y)
            v0 = H.state(tab, X, Y)
            @test all(d[1:3] .== v0[1:3])                     # the same values as state
            for (col, dir) in ((4, (1, 0)), (5, (0, 1)), (6, (1, 0)), (7, (0, 1)), (8, (1, 0)), (9, (0, 1)))
                fld = (col - 2) ÷ 2                           # 1 ρ, 2 nₑ, 3 χ
                h = 1e-6
                # the difference must stay in the cell (the table has slope breaks 1e-9 apart at partition-function nodes)
                c0 = H.locate(tab, X, Y)[1:2]
                (H.locate(tab, X + h * dir[1], Y + h * dir[2])[1:2] == c0 &&
                 H.locate(tab, X - h * dir[1], Y - h * dir[2])[1:2] == c0) || continue
                fd = (H.state(tab, X + h * dir[1], Y + h * dir[2])[fld] - H.state(tab, X - h * dir[1], Y - h * dir[2])[fld]) / (2h)
                worst = max(worst, abs(fd - d[col]) / max(abs(fd), 1.0))      # round-off of the difference ~1e-9
            end
        end
        @test worst < 1e-6
        H.free_embedded!(ws)
    end

    @testset "τ on the height grid ($top)" for top in (:exp_tail, :half_cell, :zero)
        z = collect(range(2.0e6, -4.0e5; length = 60))
        chi0 = exp.(range(log(1e-12), log(1e-4); length = 60)) .* (1 .+ 0.3 .* sin.(1:60))
        τ = zeros(60)
        method = H.tau_column!(τ, chi0, z; top = top, mu = 0.8)
        f(c) = (t = zeros(60); H.tau_column!(t, c, z; top = top, mu = 0.8); t)
        τbar = randn(rng, 60) ./ max.(τ, 1e-300); τ[1] == 0 && (τbar[1] = 1.0)   # τ₁ = 0 with top = :zero
        χbar = zeros(60)
        H.tau_column_vjp!(χbar, τbar, chi0, z, method; mu = 0.8)
        dχ = chi0 .* randn(rng, 60)
        @test fd_pair_error(f, chi0, dχ, τbar, sum(χbar .* dχ)) < 1e-8
    end

    @testset "log τ on the mass axis" begin
        fx = load_tau_fixture("11x12", Colon())
        lm = fx.lt .+ 1.0
        ws = H.prepare_embedded(comm, :column_hse_logm; axis = lm, x = fx.x, y = fx.y, eos = tab, g = 274.0,
                                column = H.ColumnMassOptions(align = "none"))
        r = H.snapshot(H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz)); H.free_embedded!(ws)
        lbar = randn(rng, size(fx.lnT))
        Xbar = zeros(size(fx.lnT)); Ybar = zeros(size(fx.lnT))
        H.PoissonTau.logtau_mass_vjp!(Xbar, Ybar, lbar, fx.lnT, r.lnP, lm, tab)
        dX = 0.05 .* randn(rng, size(fx.lnT)); dY = 0.05 .* randn(rng, size(fx.lnT))
        fX(X) = H.PoissonTau.logtau_mass(X, r.lnP, lm, tab)
        fY(Y) = H.PoissonTau.logtau_mass(fx.lnT, Y, lm, tab)
        @test fd_pair_error(fX, fx.lnT, dX, lbar, sum(Xbar .* dX)) < 1e-7
        @test fd_pair_error(fY, r.lnP, dY, lbar, sum(Ybar .* dY)) < 1e-7
    end

    @testset "inclined τ (azimuth $φ)" for φ in (0.0, 30.0, 90.0)
        fz = load_z_fixture("11x12", Colon())
        nz, ny, nx = size(fz.lnT)
        par = H.slab_par(comm, nx, ny, nz)
        v = H.ViewOptions(mu = 0.8, azimuth_deg = φ, geometry = :inclined); t = H.slant(v)
        dx = fz.x[2] - fz.x[1]; dy = fz.y[2] - fz.y[1]
        chi0 = exp.(-(fz.z .- fz.z[end]) ./ 1.5e5 .- 9.0) .* (1 .+ 0.2 .* rand(rng, nz, ny, nx))
        f(c) = (τ = similar(c); H.inclined_tau!(τ, zeros(ny, nx), zeros(UInt8, ny, nx), par, c, fz.z, dx, dy, 0.8, t); τ)
        ttm = zeros(UInt8, ny, nx); τ = similar(chi0)
        H.inclined_tau!(τ, zeros(ny, nx), ttm, par, chi0, fz.z, dx, dy, 0.8, t)
        τbar = randn(rng, size(τ)) ./ τ
        χbar = zeros(size(chi0))
        H.inclined_tau_vjp!(χbar, τbar, par, chi0, fz.z, dx, dy, 0.8, t, ttm)
        dχ = chi0 .* randn(rng, size(chi0))
        @test fd_pair_error(f, chi0, dχ, τbar, sum(χbar .* dχ)) < 1e-8
        H.free_parallel!(par)
    end

    @testset "Heun column on the $(mass ? "mass" : "τ") axis: replay and frozen-step adjoint" for mass in (false, true)
        fx = load_tau_fixture("11x12", Colon())
        lt = mass ? fx.lt .+ 1.0 : fx.lt
        X = fx.lnT[:, 3, 4]; n = length(lt)
        lnP = zeros(n); z = zeros(n)
        tape = H.PoissonTau.HeunTape()
        @test H.PoissonTau.hse_tau!(lnP, z, X, lt, tab, 274.0; mu = 0.9, mass = mass, tape = tape)
        lnP2 = zeros(n); z2 = zeros(n)
        H.PoissonTau.hse_tau_replay!(lnP2, z2, X, lt, tab, 274.0, tape; mu = 0.9, mass = mass)
        # the replay is the recorded computation, with the implicit top closure solved to round-off (the forward's damped
        # iteration stops at 1e-10)
        @test maximum(abs, lnP2 .- lnP) < 1e-9 && maximum(abs, z2 .- z) < 1e-9 * maximum(abs, z)
        ubar = randn(rng, n); zbar = randn(rng, n) ./ 1e5
        Xbar = zeros(n)
        H.PoissonTau.hse_tau_vjp!(Xbar, ubar, zbar, X, lt, tab, 274.0, tape; mu = 0.9, mass = mass)
        out(Xp) = (a = zeros(n); b = zeros(n); H.PoissonTau.hse_tau_replay!(a, b, Xp, lt, tab, 274.0, tape; mu = 0.9, mass = mass); vcat(a, b))
        dX = 0.05 .* randn(rng, n)
        @test fd_pair_error(out, X, dX, vcat(ubar, zbar), sum(Xbar .* dX)) < 1e-8
    end

    @testset "RK4 column (anchor $anchor, adapt $adapt)" for anchor in (:bottom, :top, :height), adapt in (true, false)
        fz = load_z_fixture("11x12", Colon())
        X = fz.lnT[:, 5, 6]; z = fz.z; n = length(z)
        Pa = anchor_pressure(fz.lnT, z, fz.P_ref, fz.g, tab, anchor)
        o = H.HSEOpts(anchor = anchor, P_ref = Pa, z_ref = (z[1] + z[end]) / 2, g = fz.g, adapt = adapt)
        u = fill(NaN, n); m = fill(NaN, n)
        tape = H.RK4Tape()
        H.hse_column!(u, m, X, z, tab, o; tape = tape)
        u2 = fill(NaN, n)
        H.hse_column_replay!(u2, X, z, tab, o, tape)
        @test u2 == u
        ubar = randn(rng, n)
        Xbar = zeros(n)
        H.hse_column_vjp!(Xbar, ubar, X, z, tab, o, tape)
        out(Xp) = (a = fill(NaN, n); H.hse_column_replay!(a, Xp, z, tab, o, tape); a)
        dX = 0.05 .* randn(rng, n)
        @test fd_pair_error(out, X, dX, ubar, sum(Xbar .* dX)) < 1e-8
    end


    @testset "τ-grid Poisson residual: ∇Φ in every input ($(mass ? "mass" : "τ") axis, $(incl ? "inclined" : "vertical"))" for
            mass in (false, true), incl in (false, true)
        fx = load_tau_fixture("11x12", Colon()); lt = mass ? fx.lt .+ 1.0 : fx.lt
        view = incl ? INC8 : PPV
        B = (fx.Bx, fx.By, fx.Bz)
        wc = H.prepare_embedded(comm, mass ? :column_hse_logm : :column_hse_ltau; axis = lt, x = fx.x, y = fx.y, eos = tab,
                                g = 274.0, column = H.ColumnTauOptions(align = "ptot"), view = view)
        r0 = H.snapshot(H.solve_embedded!(wc, fx.lnT, B...))
        par = wc.par; dx = fx.x[2] - fx.x[1]; dy = fx.y[2] - fx.y[1]
        cut = mass ? -1.5 : -4.0
        pr, c0 = H.PoissonTau.tp_setup(par, tab, 274.0, lt, copy(fx.lnT), copy.(B)..., r0.z, dx, dy;   # pr keeps these arrays logtau_cut = cut, mu = view.mu,
                                       slant = H.slant(view), mass = mass)
        H.PoissonTau.evaluate!(pr, r0.lnP, c0); H.PoissonTau.tp_weights!(pr, 274.0, dx)
        kc = pr.kc; nt = size(fx.lnT, 1)
        u = r0.lnP .+ 0.01 .* smooth_field(rng, size(fx.lnT)...) .* ((1:nt) .> kc)   # off the column HSE, below the cut
        c = c0 .+ 2e3 .* randn(rng, size(c0))
        g = H.PoissonTau.resid_vjp(pr, u, c)
        f(du, dc, dX, dB, dzr) = begin
            pr.lT .= fx.lnT .+ dX; pr.Bx .= B[1] .+ dB[1]; pr.By .= B[2] .+ dB[2]; pr.Bz .= B[3] .+ dB[3]
            z0 = copy(pr.zrel); pr.zrel .+= dzr
            v = H.PoissonTau.evaluate!(pr, u .+ du, c .+ dc)[1]
            pr.zrel .= z0; pr.lT .= fx.lnT; pr.Bx .= B[1]; pr.By .= B[2]; pr.Bz .= B[3]
            v
        end
        z3 = zeros(size(fx.lnT))
        du = 0.01 .* randn(rng, size(fx.lnT)) .* ((1:nt) .>= kc)
        dc = 1e3 .* randn(rng, size(c0))
        dX = 0.01 .* randn(rng, size(fx.lnT))
        Bs = maximum(abs, fx.Bz)
        dB = ntuple(_ -> 0.01 * Bs .* randn(rng, size(fx.lnT)), 3)
        dzr = 1e3 .* randn(rng, size(pr.zrel)) .* ((1:kc) .< kc)
        for (name, args, pairing) in (
                ("ln P", (du, 0 .* dc, z3, (z3, z3, z3), 0 .* dzr), sum(g.ubar .* du)),
                ("c", (z3, dc, z3, (z3, z3, z3), 0 .* dzr), sum(g.cbar .* dc)),
                ("ln T", (z3, 0 .* dc, dX, (z3, z3, z3), 0 .* dzr), sum(g.Xbar .* dX)),
                ("B", (z3, 0 .* dc, z3, dB, 0 .* dzr), sum(g.Bbar[1] .* dB[1]) + sum(g.Bbar[2] .* dB[2]) + sum(g.Bbar[3] .* dB[3])),
                ("heights above the cut", (z3, 0 .* dc, z3, (z3, z3, z3), dzr), sum(g.zrelbar .* dzr)))
            best = Inf
            for h in (1e-3, 1e-4, 1e-5, 1e-6)
                d1 = (f((h .* a for a in args[1:3])..., h .* args[4], h .* args[5]) -
                      f((-h .* a for a in args[1:3])..., -h .* args[4], -h .* args[5])) / 2h
                best = min(best, abs(d1 - pairing) / max(abs(d1), abs(pairing), 1e-300))
            end
            @info "∇Φ check" name mass incl best
            @test best < 1e-6
        end
        H.free_embedded!(wc)
    end
  end
  if ADJ_GROUP in ("cases", "all")
    @testset "embedded: $(case.name)" for case in filter(c -> occursin(ADJ_CASES, c.name), adjoint_cases())
        inp = adjoint_inputs(case.grid)
        r = adjoint_dot_error(comm, case, inp, tab)
        @info "adjoint check" case = case.name err = r.err lhs = r.lhs rhs = r.rhs status = r.status
        @test r.err < case.tol
        @test r.status in (:exact, :stationary)
    end

  end
  if ADJ_GROUP in ("units", "all")
    @testset "column modes are local: a cotangent at one node reaches one column" for (mode, grid) in
            ((:column_hse_ltau, :ltau), (:column_hse_logm, :logm), (:column_hse_z, :z))
        inp = adjoint_inputs(grid)
        case = (mode = mode, view = PPV, align = "none", anchor = :bottom, adapt = true, top = :exp_tail, poisson = (;))
        ws = adjoint_workspace(comm, case, inp, tab)
        H.solve_embedded!(ws, inp.lnT, zero(inp.lnT), zero(inp.lnT), zero(inp.lnT); record = true)
        bar = H.EquilibriumCotangent(ws)
        bar.rho[20, 4, 5] = 1.0
        adj = H.adjoint_embedded!(ws, bar)
        others = copy(adj.lnT); others[:, 4, 5] .= 0.0
        @test maximum(abs, others) == 0.0
        @test maximum(abs, adj.lnT[:, 4, 5]) > 0.0
        H.free_embedded!(ws)
    end

    @testset "refusals" begin
        inp = adjoint_inputs(:ltau)
        case = (mode = :column_hse_ltau, view = PPV, align = "ptot", anchor = :bottom, adapt = true, top = :exp_tail, poisson = (;))
        ws = adjoint_workspace(comm, case, inp, tab)
        H.solve_embedded!(ws, inp.lnT, inp.Bx, inp.By, inp.Bz)
        @test_throws H.InvalidInput H.adjoint_embedded!(ws, H.EquilibriumCotangent(ws))          # not recorded
        H.solve_embedded!(ws, inp.lnT, inp.Bx, inp.By, inp.Bz; record = true)
        H.solve_embedded!(ws, inp.lnT .+ 0.01, inp.Bx, inp.By, inp.Bz)                            # a later solve
        @test_throws H.InvalidInput H.adjoint_embedded!(ws, H.EquilibriumCotangent(ws))
        ne = H.snapshot(H.solve_embedded!(ws, inp.lnT, inp.Bx, inp.By, inp.Bz)).ne
        H.solve_embedded!(ws, inp.lnT; lnne = log.(ne), record = true)                             # given nₑ: forward only
        @test_throws H.InvalidInput H.adjoint_embedded!(ws, H.EquilibriumCotangent(ws))
        bad = H.EquilibriumCotangent(ws); bad.rho = zeros(3, 3, 3)
        H.solve_embedded!(ws, inp.lnT, inp.Bx, inp.By, inp.Bz; record = true)
        @test_throws H.InvalidInput H.adjoint_embedded!(ws, bad)                                  # wrong shape
        H.free_embedded!(ws)
    end

    # the forward tangent (tangent_embedded!, column modes on the τ and mass axes) against central differences of every
    # output and against the adjoint. Directions in ln T and in B. B moves z by ~0.1 m on heights of ~1.6e8 m, so a
    # central difference of z has a round-off floor of ~1e-7/h relative, and on the mass axis (P = μ g m fixed, B²/2μ₀ on
    # top of it) a larger truncation error: the best step there is ~1e-3, good to ~1e-4. An output the tangent leaves
    # exactly zero (P on the mass axis) must have a central difference at round-off (1e-10 of its value), not a relative
    # error against it.
    @testset "JVP: $(case.name), $(bdir ? "B" : "ln T") direction" for case in
            filter(c -> c.mode in (:column_hse_ltau, :column_hse_logm), adjoint_cases(; poisson = false)), bdir in (false, true)
        (bdir && !case.B) && continue
        inp = adjoint_inputs(case.grid); nk, NY, NX = size(inp.lnT)
        ws = adjoint_workspace(comm, case, inp, tab); ir = H.owned_columns(ws)
        r = MersenneTwister(31)
        dT = bdir ? zeros(nk, NY, length(ir)) : 0.05 .* smooth_field(r, nk, NY, NX)[:, :, ir]
        Bs = max(maximum(abs, inp.Bx), maximum(abs, inp.By), maximum(abs, inp.Bz), 1e-3)
        dB = ntuple(_ -> bdir ? 0.05 * Bs .* smooth_field(r, nk, NY, NX)[:, :, ir] : zeros(nk, NY, length(ir)), 3)
        lnT = off_breaks(inp.lnT[:, :, ir], tab)
        B0 = case.B ? (inp.Bx[:, :, ir], inp.By[:, :, ir], inp.Bz[:, :, ir]) : ntuple(_ -> zeros(nk, NY, length(ir)), 3)
        res = H.snapshot(H.solve_embedded!(ws, lnT, B0...; record = true))
        tan = H.tangent_embedded!(ws, dT; Bx = dB[1], By = dB[2], Bz = dB[3])
        outs = (:Pgas, :lnP, :rho, :ne, :chi500, :z)
        bar = H.EquilibriumCotangent(ws); lhs = 0.0
        for nm in outs
            v = getfield(res, nm)
            b = randn(r, nk, NY, NX)[:, :, ir] ./ (nm == :z ? fill(1e5, size(v)) : ifelse.(v .== 0, 1.0, abs.(v)))
            getfield(bar, nm) .= b; lhs += sum(b .* getfield(tan, nm))
        end
        adj = H.adjoint_embedded!(ws, bar)
        rhs = sum(adj.lnT .* dT) + sum(adj.Bx .* dB[1]) + sum(adj.By .* dB[2]) + sum(adj.Bz .* dB[3])
        @test abs(lhs - rhs) <= 1e-8 * max(abs(lhs), abs(rhs))
        D(h) = (rp = H.snapshot(H.solve_embedded!(ws, lnT .+ h .* dT, (B0 .+ h .* dB)...));
                rm = H.snapshot(H.solve_embedded!(ws, lnT .- h .* dT, (B0 .- h .* dB)...));
                Dict(nm => (getfield(rp, nm) .- getfield(rm, nm)) ./ (2h) for nm in outs))
        best = Dict(nm => Inf for nm in outs)
        mass = case.mode == :column_hse_logm
        for h in (bdir ? (1e-1, 3e-2, 1e-2, 3e-3, 1e-3) : (1e-3, 1e-4, 1e-5))
            d1 = D(h); d2 = D(h / 2)
            for nm in outs, d in (d1[nm], d2[nm], (4 .* d2[nm] .- d1[nm]) ./ 3)
                t = getfield(tan, nm); v = getfield(res, nm)
                # a zero tangent: the difference relative to the value, scaled so that 1e-10 of it reads as 1e-6
                best[nm] = min(best[nm], maximum(abs, t) == 0 ? 1e4 * maximum(abs, d) / (1 + maximum(abs, v)) :
                                         maximum(abs, d .- t) / maximum(abs, d))
            end
        end
        @info "JVP check" case = case.name direction = bdir ? "B" : "ln T" best...
        for nm in outs
            @test best[nm] < (bdir && nm == :z ? (mass ? 2e-4 : 1e-5) : 1e-6)
        end
        H.free_embedded!(ws)
    end

    # The Poisson modes and the column HSE on the height grid: the tangent is the transpose of the adjoint (the dot
    # product with every output's cotangent).
    @testset "JVP: $(case.name)" for case in filter(c -> c.mode in (:mhs_poisson_ltau, :mhs_poisson_logm, :mhs_poisson_z, :column_hse_z) &&
            (isempty(get(ENV, "JVP_CASES", "")) || occursin(ENV["JVP_CASES"], c.name)), adjoint_cases())
        inp = adjoint_inputs(case.grid); nk, NY, NX = size(inp.lnT)
        ws = adjoint_workspace(comm, case, inp, tab); ir = H.owned_columns(ws)
        r = MersenneTwister(37)
        dT = 0.05 .* smooth_field(r, nk, NY, NX)[:, :, ir]
        Bs = max(maximum(abs, inp.Bx), maximum(abs, inp.By), maximum(abs, inp.Bz), 1e-3)
        dB = ntuple(_ -> 0.05 * Bs .* smooth_field(r, nk, NY, NX)[:, :, ir], 3)
        lnT = off_breaks(inp.lnT[:, :, ir], tab); B0 = (inp.Bx[:, :, ir], inp.By[:, :, ir], inp.Bz[:, :, ir])
        res = H.snapshot(H.solve_embedded!(ws, lnT, B0...; record = true))
        tan = H.tangent_embedded!(ws, dT; Bx = dB[1], By = dB[2], Bz = dB[3])
        outs = (:Pgas, :lnP, :rho, :ne, :chi500, :tau500, :logtau500, :z)
        bar = H.EquilibriumCotangent(ws); lhs = 0.0
        for nm in outs
            v = getfield(res, nm)
            b = randn(r, nk, NY, NX)[:, :, ir] ./ (nm == :z ? fill(1e5, size(v)) : nm == :logtau500 ? ones(size(v)) :
                                                   ifelse.(v .== 0, 1.0, abs.(v)))
            getfield(bar, nm) .= ifelse.(isfinite.(v), b, 0.0); lhs += sum(ifelse.(isfinite.(v), b .* getfield(tan, nm), 0.0))
        end
        lhs = gsum_ws(ws, lhs)
        adj = H.adjoint_embedded!(ws, bar)
        rhs = gsum_ws(ws, sum(adj.lnT .* dT) + sum(adj.Bx .* dB[1]) + sum(adj.By .* dB[2]) + sum(adj.Bz .* dB[3]))
        @info "Poisson JVP dot product" case = case.name lhs rhs rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
        @test abs(lhs - rhs) <= 1e-5 * max(abs(lhs), abs(rhs))
        H.free_embedded!(ws)
    end

    # τ₅₀₀'s tangent at a frozen top closure is the transpose of its adjoint, for every closure (a column whose exponential
    # tail holds, one where it falls back to the half cell, and top = :zero)
    @testset "τ tangent: the transpose of its adjoint ($top, $(kind))" for top in (:exp_tail, :half_cell, :zero),
            kind in (:tail, :flat)
        z = collect(range(2.0e6, -2.0e5; length = 30)); r = MersenneTwister(5)
        chi = kind === :tail ? 1e-9 .* exp.(-z ./ 1.5e5) : fill(1e-6, 30)     # flat: no exponential tail (χ₂ = χ₁)
        τ = zeros(30); m = H.tau_column!(τ, chi, z; top = top, mu = 0.7)
        cd = chi .* randn(r, 30); tb = randn(r, 30)
        jv = H.tau_column_jvp!(zeros(30), chi, cd, z, m; mu = 0.7)
        vj = H.tau_column_vjp!(zeros(30), tb, chi, z, m; mu = 0.7)
        @test dot(tb, jv) ≈ dot(vj, cd) rtol = 1e-12
    end

    @testset "Newton decrement: only from a solve that ended normally" begin
        par = H.slab_par(comm, 3, 2, 4); G = reshape(collect(1.0:24.0), 4, 2, 3)
        op(k) = (Hop! = (_, out, v) -> (out .= k .* v), Mop! = (_, out, r) -> copyto!(out, r), proj! = identity)
        nd(k, G, Φ; kw...) = H.PoissonZ.newton_decrement(op(k), par, nothing, G, Φ; kw...)
        a = nd(2.0, G, 3.0); @test a.accepted && a.flag === :converged && a.decrement ≈ sum(abs2, G) / 2 / 6
        for k in (-1.0, 0.0, NaN)
            b = nd(k, G, 3.0); @test !b.accepted && isnan(b.decrement) && b.flag === :breakdown_pAp
        end
        @test nd(2.0, zero(G), 3.0).decrement === 0.0 && nd(2.0, zero(G), 3.0).flag === :zero_rhs
        @test nd(2.0, G, 0.0).accepted && nd(2.0, G, 0.0).flag === :zero_objective
        for Φ in (NaN, Inf, -1.0); @test !nd(2.0, G, Φ).accepted; end
        spread = (Hop! = (_, out, v) -> (out .= (10.0 .^ (G ./ 4)) .* v), Mop! = op(1.0).Mop!, proj! = identity)
        b = H.PoissonZ.newton_decrement(spread, par, nothing, G, 3.0; maxit = 2); @test b.flag === :maxit && !b.accepted   # far from solved
    end

    # The alignment reference. With the median of each solve, a change of the median column moves every other column
    # by its own amount (the shift is the reference change times that column's scale height). With the reference fixed,
    # the other columns move only by the uniform gauge shift. The derivatives with it fixed pass the dot-product check.
    # (On the mass axis the bottom pressure is μ g m in every column, so with B = 0 ln T cannot move the median; only the
    # fixed case is checked there.)
    @testset "alignment reference: median vs fixed ($(mass ? "mass" : "τ") axis)" for mass in (false, true)
        grid = mass ? :logm : :ltau; inp = adjoint_inputs(grid); nk, NY, NX = size(inp.lnT)
        case = (mode = mass ? :column_hse_logm : :column_hse_ltau, view = PPV, align = "ptot", anchor = :bottom,
                adapt = true, top = :exp_tail, poisson = (;))
        Z = ntuple(_ -> zeros(nk, NY, NX), 3)
        spread = Dict{Bool,Float64}()
        for fixed in (false, true)
            ws = adjoint_workspace(comm, case, inp, tab)
            r0 = H.snapshot(H.solve_embedded!(ws, inp.lnT, Z...))
            fixed && H.set_alignment_reference!(ws, H.alignment_reference(ws))
            @test H.alignment_reference(ws) ≈ median(vec(r0.lnP[end, :, :]))      # B = 0: P_tot = P
            bott = vec(r0.lnP[end, :, :]); m = sortperm(bott)[cld(length(bott), 2)]      # a middle column
            j0, i0 = Tuple(CartesianIndices((NY, NX))[m])
            lT = copy(inp.lnT); lT[:, j0, i0] .+= 0.02
            r1 = H.snapshot(H.solve_embedded!(ws, lT, Z...))
            dz = r1.z .- r0.z; others = [CartesianIndex(j, i) for j in 1:NY, i in 1:NX if (j, i) != (j0, i0)]
            shifts = [dz[k, I] for k in 1:nk, I in others]
            spread[fixed] = (maximum(shifts) - minimum(shifts)) / maximum(abs, r0.z)
            H.free_embedded!(ws)
        end
        @info "alignment: spread of the other columns' height change" mass median = spread[false] fixed = spread[true]
        @test spread[true] < 1e-12
        mass || @test spread[false] > 1e3 * max(spread[true], 1e-16)
        c = (name = "fixed reference", mode = case.mode, grid = grid, view = PPV, align = "ptot", anchor = :bottom,
             adapt = true, top = :exp_tail, B = true, tol = 1e-6, poisson = (;), freeze = true)
        r = adjoint_dot_error(comm, c, inp, tab)
        @test r.err < 1e-6
        ws = adjoint_workspace(comm, merge(case, (align = "none",)), inp, tab)
        @test_throws H.InvalidInput H.set_alignment_reference!(ws, 10.0)                      # align = "none"
        H.free_embedded!(ws)
        @test !isempty(H.option_errors(H.ColumnTauOptions(align_reference = Inf), inp.axis))
    end

    # The layer scales of the Poisson weights: fixing those of a solve reproduces it, and its derivatives (the weights now
    # constants) pass the dot-product check.
    @testset "Poisson layer scales fixed: $(case.name)" for case in
            filter(c -> c.name in ("mhs-poisson-z", "mhs-poisson-ltau", "mhs-poisson-logm"), adjoint_cases())
        inp = adjoint_inputs(case.grid)
        ws = adjoint_workspace(comm, case, inp, tab)
        lT = off_breaks(inp.lnT, tab)
        r0 = H.snapshot(H.solve_embedded!(ws, lT, inp.Bx, inp.By, inp.Bz))
        H.set_layer_scales!(ws, H.layer_scales(ws))
        r1 = H.snapshot(H.solve_embedded!(ws, lT, inp.Bx, inp.By, inp.Bz))
        @test r1.lnP == r0.lnP && r1.z == r0.z
        @test r1.status.stats["layer_scales_fixed"] && !r0.status.stats["layer_scales_fixed"]
        @test_throws H.InvalidInput H.set_layer_scales!(ws, (H = [1.0, -1.0],))
        H.free_embedded!(ws)
        r = adjoint_dot_error(comm, merge(case, (freeze = true,)), inp, tab)
        @info "adjoint check, layer scales fixed" case = case.name err = r.err status = r.status
        @test r.err < case.tol
        @test r.status == :stationary
    end

    # A Poisson solve short of its stationary point has no implicit-function derivative: the adjoint refuses by default
    # (it used to return cotangents off by order one), warns or returns quietly on request; options that change Φ are
    # refused.
    @testset "Poisson adjoint: stationarity and options" begin
        inp = adjoint_inputs(:z)
        case = only(filter(c -> c.name == "mhs-poisson-z", adjoint_cases()))
        ws = adjoint_workspace(comm, merge(case, (poisson = (max_steps = 3,),)), inp, tab)    # polish = 0, a short solve
        H.solve_embedded!(ws, off_breaks(inp.lnT, tab), inp.Bx, inp.By, inp.Bz; record = true)
        bar = H.EquilibriumCotangent(ws); bar.Pgas .= 1e-3
        @test_throws H.InvalidInput H.adjoint_embedded!(ws, bar)
        adj = @test_logs (:warn,) match_mode=:any H.adjoint_embedded!(ws, bar; on_not_stationary = :warn)
        @test adj.status == :not_stationary
        @test H.adjoint_embedded!(ws, bar; on_not_stationary = :ignore).status == :not_stationary
        @test_throws H.InvalidInput H.adjoint_embedded!(ws, bar; on_not_stationary = :maybe)
        # the tangent assesses the same recorded state (`recorded_stationarity`, shared) and decides alike
        dT = fill(0.01, size(ws.tape.lnT))
        @test_throws H.InvalidInput H.tangent_embedded!(ws, dT)
        @test_logs (:warn,) match_mode=:any H.tangent_embedded!(ws, dT; on_not_stationary = :warn)
        @test H.tangent_embedded!(ws, dT; on_not_stationary = :ignore) isa H.EquilibriumCotangent
        @test_throws H.InvalidInput H.tangent_embedded!(ws, dT; on_not_stationary = :maybe)
        a = H.recorded_stationarity(ws); @test a === H.recorded_stationarity(ws)      # assessed once per record
        @test a.accepted && a.decrement > 1e-6 && a.flag === :converged
        # an assessment whose own solve fails must not pass for a small decrement: with an indefinite Hessian the first
        # CG step finds negative curvature and leaves Δ = 0, a decrement of 0. The tangent and the adjoint both refuse.
        r = H.recorded_newton(ws)
        negative!(p, out, v) = (r.op.Hop!(p, out, v); out .*= -1; out)
        ws.cache[:record_newton] = merge(r, (op = merge(r.op, (Hop! = negative!,)),)); delete!(ws.cache, :record_stationarity)
        a = H.recorded_stationarity(ws)
        @test !a.accepted && isnan(a.decrement) && a.flag === :breakdown_pAp && a.its == 0
        @test_throws H.InvalidInput H.tangent_embedded!(ws, dT)
        @test_throws H.InvalidInput H.adjoint_embedded!(ws, bar)
        @test H.adjoint_embedded!(ws, bar; on_not_stationary = :ignore).status == :not_stationary
        H.free_embedded!(ws)
        inp = adjoint_inputs(:ltau)
        case = only(filter(c -> c.name == "mhs-poisson-ltau", adjoint_cases()))
        ws = adjoint_workspace(comm, merge(case, (poisson = merge(case.poisson, (horiz_weight = 2.0,)),)), inp, tab)
        H.solve_embedded!(ws, off_breaks(inp.lnT, tab), inp.Bx, inp.By, inp.Bz; record = true)
        @test_throws H.InvalidInput H.adjoint_embedded!(ws, H.EquilibriumCotangent(ws); on_not_stationary = :ignore)
        H.free_embedded!(ws)
    end

    # A solve that never took a step returns its start. Only a start it found converged is a solution; one left by
    # a failed first step (no descent, the EOS domain) or a step limit is not, and neither derivative may pass it for one.
    @testset "zero steps: only a converged start is stationary ($(case.name))" for case in
            filter(c -> c.name in ("mhs-poisson-z", "mhs-poisson-ltau", "mhs-poisson-logm"), adjoint_cases())
        inp = adjoint_inputs(case.grid)
        ws = adjoint_workspace(comm, merge(case, (poisson = merge(case.poisson, (polish = 0,)),)), inp, tab)
        # a CG tolerance above 1 (refused as an input, so set here) accepts the zero step: the first line search finds no decrease
        loose(o) = typeof(o)(; (f => getfield(o, f) for f in fieldnames(typeof(o)))..., cg_tol = 2.0)
        ws.poisson = loose(ws.poisson)
        H.solve_embedded!(ws, off_breaks(inp.lnT, tab), inp.Bx, inp.By, inp.Bz; record = true)
        st = ws.tape.res.status; @test st.valid && st.steps == 0 && st.reason === :no_descent
        bar = H.EquilibriumCotangent(ws); bar.Pgas .= 1e-3; dT = fill(0.01, size(ws.tape.lnT))
        for reason in (:no_descent, :domain_limited, :max_steps)
            st.reason = reason; delete!(ws.cache, :record_stationarity)
            a = H.recorded_stationarity(ws)
            @test !H.converged_at_start(st) && a.flag !== :converged_at_start && !(a.accepted && a.decrement <= 1e-6)
            @test_throws H.InvalidInput H.adjoint_embedded!(ws, bar)
            @test_throws H.InvalidInput H.tangent_embedded!(ws, dT)
            @test H.adjoint_embedded!(ws, bar; on_not_stationary = :ignore).status == :not_stationary
        end
        H.free_embedded!(ws)
    end

    # Converged without a step in two ways, against central differences of the solve. An equilibrium to round-off (one
    # column everywhere, no field, the mass axis: no horizontal force) has the implicit derivative: a perturbed input
    # makes the solver step. A start accepted within rms_atol is returned for the perturbed inputs too.
    @testset "converged at the start: $kind" for kind in ("round-off", "rms_atol")
        accept = kind == "rms_atol"         # (on the mass axis the start's pressure does not depend on T)
        case = only(filter(c -> c.name == (accept ? "mhs-poisson-ltau" : "mhs-poisson-logm"), adjoint_cases()))
        inp = adjoint_inputs(case.grid); nk, NY, NX = size(inp.lnT); poisson = accept ? merge(case.poisson, (rms_atol = 1e6,)) : case.poisson
        ws = adjoint_workspace(comm, merge(case, (poisson = poisson,)), inp, tab)
        lnT = off_breaks(inp.lnT, tab); accept || (lnT = repeat(lnT[:, 1:1, 1:1], 1, NY, NX)); B0 = zeros(size(lnT))
        dT = 0.05 .* smooth_field(MersenneTwister(3), nk, NY, NX); h = 1e-3
        solve(T) = (r = H.snapshot(H.solve_embedded!(ws, T, B0, B0, B0; record = true)); (copy(r.lnP), ws.tape.res.status.steps))
        (p, np), (m, _) = solve(lnT .+ h .* dT), solve(lnT .- h .* dT); fd = (p .- m) ./ 2h
        solve(lnT); st = ws.tape.res.status
        @test H.converged_at_start(st) && H.start_accepted(st, ws.poisson) == accept && (np == 0) == accept
        @test H.recorded_stationarity(ws).flag === :converged_at_start
        tan = H.tangent_embedded!(ws, dT); @test norm(tan.lnP .- fd) <= 1e-3 * norm(fd)
        bar = H.EquilibriumCotangent(ws); bar.lnP .= randn(MersenneTwister(4), size(fd)); adj = H.adjoint_embedded!(ws, bar)
        @test adj.status == :stationary
        @test sum(adj.lnT .* dT) ≈ sum(bar.lnP .* tan.lnP) rtol = 1e-5
        H.free_embedded!(ws)
    end

    # The calls an inversion repeats allocate nothing that grows with the slab once warmed up: the workspace keeps its
    # buffers and record, the per-chunk scratch is pooled, and `out` takes the caller's arrays. Bytes per call on the
    # 11 × 12 and 24 × 18 fixtures, references fixed (as an inversion runs): what is left is per call and per thread
    # (task launches, the status), the same for both. The tangent's and the adjoint's results equal those of new arrays.
    @testset "allocations do not grow with the slab: $(case.name)" for case in
            filter(c -> c.name in ("column-hse-ltau", "column-hse-logm", "column-hse-z anchor bottom"), adjoint_cases())
        bytes(f) = (f(); f(); minimum(@allocated(f()) for _ in 1:3))
        tangent = case.mode in (:column_hse_ltau, :column_hse_logm)
        per = map(("11x12", "24x18")) do tag
            inp = adjoint_inputs(case.grid, tag)
            ws = adjoint_workspace(comm, case, inp, tab)
            lT = off_breaks(inp.lnT, tab)
            B = case.B ? (inp.Bx, inp.By, inp.Bz) : ntuple(_ -> zeros(size(lT)), 3)
            freeze_references!(ws, lT, B)
            solve = bytes(() -> H.solve_embedded!(ws, lT, B...))
            recorded = bytes(() -> H.solve_embedded!(ws, lT, B...; record = true))
            bar = H.EquilibriumCotangent(ws); bar.rho .= 1 ./ ws.res.rho; bar.z .= 1e-5
            adj = H.adjoint_embedded!(ws, bar)
            fresh = copy(adj.lnT)
            adjoint = bytes(() -> H.adjoint_embedded!(ws, bar; out = adj))
            @test adj.lnT == fresh
            dT = 0.01 .* lT
            tan = tangent ? H.tangent_embedded!(ws, dT) : nothing
            fz = tangent ? copy(tan.z) : nothing
            tbytes = tangent ? bytes(() -> H.tangent_embedded!(ws, dT; out = tan)) : 0
            tangent && @test tan.z == fz
            H.free_embedded!(ws)
            (cols = length(inp.x) * length(inp.y), b = (solve, recorded, adjoint, tbytes))
        end
        growth = (per[2].b .- per[1].b) ./ (per[2].cols - per[1].cols)        # bytes per added column
        @info "allocations per call (11x12, 24x18) and per added column" case.name per[1].b per[2].b growth
        @test all(<(8), growth)
    end
  end
end

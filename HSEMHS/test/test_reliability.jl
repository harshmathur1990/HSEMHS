# reliability = :logistic of the hybrid balance (balance_model = :anisotropic, aniso_eps > 0): the rows of face f × R_f,
# R_f = R_min + (1 − R_min)/(1 + 10^(−p (log10 τ_f − log10 τ_c))) of the fixed axis (constant data). Rows = R_f × the
# unscaled rows; the row JVP against central differences, the dot test, Aop! = Jᵀ W R² J + ereg, wnorm2 and the gradient
# against explicit sums over the rows with the raw wf (consistent and frozen β, the cut and the τ = 1 anchor without a
# cut); column blocks exact; the Fourier preconditioner exact on one mode; R_min = 1 and :none bit-identical to the
# solve without the key; a cut solve converges, a no-cut solve descends; checkpoint and resume; refusals; config hash;
# allocations.

@isdefined(ETABLE) || include("embedded_helpers.jl")

@testset "balance model hybrid: reliability" begin
    comm = MPI.COMM_WORLD
    tab = H.load_table(ETABLE)
    fx = load_tau_fixture("11x12", Colon())
    g = 274.0; nt, ny, nx = size(fx.lnT)
    par = H.slab_par(comm, nx, ny, nt)
    dx = fx.x[2] - fx.x[1]; dy = fx.y[2] - fx.y[1]
    PT = H.PoissonTau
    NOCUT = fx.lt[2]; k0 = argmin(abs.(fx.lt))
    LTC = -2.0                                                 # inside the solved layers of the cut −4 problem: R from R_min to 1
    # the problem as solve_tau sets it up; `rel` = (log10 τ_c, p, R_min) applies the reliability after the weights
    function problem(; cut = -4.0, tau1 = false, rel = nothing, lT = fx.lnT, B = (fx.Bx, fx.By, fx.Bz), noise = 0.02, prm...)
        lnP, z0, _ = PT.column_hse_tau(par, fx.lt, lT, B..., tab, g)
        pr, c = PT.tp_setup(par, tab, g, fx.lt, lT, B..., z0, dx, dy; logtau_cut = cut, balance_model = :anisotropic, prm...)
        u = copy(lnP)
        noise isa Real ? (@views u[pr.kc+1:end, :, :] .+= noise .* randn(MersenneTwister(11), nt - pr.kc, ny, nx)) :
                         (@views u[pr.kc+1:end, :, :] .+= noise(pr.kc))
        PT.evaluate!(pr, u, c)
        tau1 && (pr.kref = max(k0, pr.kc); c = pr.z[pr.kref, :, :])
        PT.evaluate!(pr, u, c); PT.tp_weights!(pr, g, dx)
        PT.face_scales!(pr); PT.face_fields!(pr, u)
        wf0 = copy(pr.wf)
        rel === nothing || PT.reliability!(pr, PT.reliability_factors(fx.lt, pr.kc, pr.n1, rel...))
        PT.evaluate!(pr, u, c)
        return pr, u, c, wf0
    end
    pβ = problem()[1]
    βm = median(filter(isfinite, vec(pβ.beta[1:end-1, :, :])))
    hyb = (aniso_beta_star = βm, aniso_eps = 0.3)
    con = (hyb..., beta_update = :consistent)
    P⊥(b, v) = v .- (b' * v) .* b
    function rows_lin(pr, f, j, i, dr, dm, db)                 # linearised rows of one face without R
        b = [pr.bfx[f, j, i], pr.bfy[f, j, i], pr.bfz[f, j, i]]; α = pr.mal[f, j, i]; e = pr.mee[f, j, i]
        R = [pr.Fx[f, j, i], pr.Fy[f, j, i], pr.Fz[f, j, i]]; G = R .- [pr.Mx[f, j, i], pr.My[f, j, i], pr.Mz[f, j, i]]
        bt = pr.bup ? db : 0.0; ad = pr.bup ? pr.mad[f, j, i] : 0.0; ed = pr.bup ? pr.med[f, j, i] : 0.0
        return vcat(b' * dr, α .* P⊥(b, dr) .+ ad * bt .* P⊥(b, R), e .* P⊥(b, dr .- dm) .+ ed * bt .* P⊥(b, G))
    end
    allrows(pr) = reduce(vcat, [PT.model_rows(pr, f, j, i) for f in 1:pr.n1-1, j in 1:ny, i in 1:nx])

    @testset "the factors" begin
        R = PT.reliability_factors(fx.lt, 1, nt, -5.5, 3.0, 1e-6)
        lf = (fx.lt[1:end-1] .+ fx.lt[2:end]) ./ 2
        @test R ≈ 1e-6 .+ (1 - 1e-6) ./ (1 .+ 10 .^ (-3 .* (lf .+ 5.5))) rtol = 1e-14
        @test all(diff(R) .>= 0) && all(1e-6 .<= R .<= 1)
        @test all(PT.reliability_factors(fx.lt, 1, nt, -5.5, 3.0, 1.0) .=== 1.0)
        @test PT.reliability_factors([-6.0, -5.0, -4.0], 1, 3, -5.0, 3.0, 0.0) ≈ [1 / (1 + 10^1.5), 1 / (1 + 10^-1.5)] rtol = 1e-14
        @info "fixture axis and R² at the cut −4 problem with log10 τ_c = $LTC" lt = (fx.lt[1], fx.lt[end]) R2 = PT.reliability_table(fx.lt, pβ.kc, PT.reliability_factors(fx.lt, pβ.kc, pβ.n1, LTC, 3.0, 1e-6) )
    end

    @testset "rows: R_f × the unscaled rows, Φ = Σ wf R² |rows|² ($name)" for (name, prm) in (("consistent", con), ("frozen", hyb))
        pn, u, c, wf0 = problem(; prm...)
        pl, _, _, _ = problem(; rel = (LTC, 3.0, 1e-6), prm...)
        n1 = pn.n1; R = pl.rel
        @test minimum(R) < 1e-3 && maximum(R) > 0.99            # the multiplier spans its range on the solved faces
        @test all(PT.model_rows(pl, f, j, i) == R[f] .* PT.model_rows(pn, f, j, i) for f in 1:n1-1, j in 1:ny, i in 1:nx)
        @test pl.wf == wf0 .* R .^ 2 && pn.wf == wf0 && all(pn.rel .== 1)
        Φe = sum(wf0[f] * sum(abs2, PT.model_rows(pl, f, j, i)) for f in 1:n1-1, j in 1:ny, i in 1:nx)
        @test PT.phi(pl) ≈ Φe rtol = 1e-13
        # R_min = 1: R ≡ 1, the same rows, Φ and operator as without
        p1, _, _, _ = problem(; rel = (LTC, 3.0, 1.0), prm...)
        v = 0.01 .* randn(MersenneTwister(5), size(pn.Rx)); a = similar(v); b = similar(v)
        PT.Aop!(pn, a, v); PT.Aop!(p1, b, v)
        @test allrows(p1) == allrows(pn) && PT.phi(p1) == PT.phi(pn) && a == b
    end

    cases = (("consistent, cut", NamedTuple(), con), ("frozen, cut", NamedTuple(), hyb),
             ("consistent, no cut, τ = 1 anchor", (cut = NOCUT, tau1 = true), con), ("frozen, no cut, τ = 1 anchor", (cut = NOCUT, tau1 = true), hyb))
    relp(cs) = haskey(cs, :cut) ? (-5.5, 3.0, 1e-6) : (LTC, 3.0, 1e-6)       # no cut: the default τ_c (top layers above it)
    @testset "Jacobian, dot test, Aop!, gradient ($name)" for (name, cs, prm) in cases
        pr, u, c, wf0 = problem(; cs..., rel = relp(cs), prm...)
        kc, n1 = pr.kc, pr.n1; R = pr.rel
        @test minimum(R) < 1e-3 && maximum(R) > 0.99
        isempty(cs) || @test pr.kref == k0 > kc
        F(u, c) = (PT.evaluate!(pr, u, c); allrows(pr))
        rng = MersenneTwister(7)
        dv = 0.01 .* randn(rng, size(pr.Rx)); dv[1, :, :] .= 100.0 .* randn(rng, ny, nx)
        F(u, c)
        J = ntuple(_ -> zeros(size(dv)), 7)
        PT.Jfull!(pr, J[1], J[2], J[3], dv); PT.Jm!(pr, J[4], J[5], J[6]); pr.bup && PT.Jb!(pr, J[7])
        Jr = reduce(vcat, [R[f] .* rows_lin(pr, f, j, i, [J[1][f, j, i], J[2][f, j, i], J[3][f, j, i]],
                                             [J[4][f, j, i], J[5][f, j, i], J[6][f, j, i]], J[7][f, j, i]) for f in 1:n1-1, j in 1:ny, i in 1:nx])
        ε = 1e-4
        shift(s) = (v = copy(u); @views v[kc+1:nt, :, :] .+= s .* dv[2:end, :, :]; (v, c .+ s .* dv[1, :, :]))
        fd = (F(shift(ε)...) .- F(shift(-ε)...)) ./ 2ε; F(u, c)
        rel = norm(fd .- Jr) / norm(Jr)
        # the reliable faces alone (R > 0.5) carry the norm; the rows of each face scale with R_f, so also per face
        @test rel < 1e-6
        # dot test of the row Jacobian through JTfull! (weights W on (δr̃, δM̃, δ ln β))
        W = ntuple(_ -> randn(rng, size(dv)), 7); foreach(w -> w[n1, :, :] .= 0, W); pr.bup || (W[7] .= 0)
        out = similar(dv); PT.JTfull!(pr, out, W[1:6]..., pr.bup ? W[7] : nothing)
        lhs = sum(sum(J[a] .* W[a]) for a in 1:7); rhs = sum(dv .* out)
        dot = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
        @test dot <= 1e-10
        # Aop! and wnorm2 against Σ_f wf R_f² |rows_lin|² with the raw wf (7 rows per face, face-major)
        Av = similar(dv); PT.Aop!(pr, Av, dv)
        wn = sum(reshape(Jr .^ 2, 7 * (n1 - 1), :) .* repeat(wf0, inner = 7))
        jx, jy, jz = similar(dv), similar(dv), similar(dv); PT.Jbal!(pr, jx, jy, jz, dv)
        wrel = abs(PT.wnorm2(pr, jx, jy, jz) / wn - 1); arel = abs(sum(dv .* Av) / (wn + sum(pr.ereg .* dv .^ 2)) - 1)
        @test wrel <= 1e-10 && arel <= 1e-10
        dv2 = 0.01 .* randn(rng, size(dv)); A2 = similar(dv); PT.Aop!(pr, A2, dv2)
        sym = abs(sum(dv2 .* Av) - sum(dv .* A2)) / abs(sum(dv .* A2))
        @test sym <= 1e-10
        # the gradient Jᵀ W R² rows of Φ/2 against central differences of Φ = Σ wf R² |rows|² (explicit with raw wf)
        Φx(u, c) = (F(u, c); sum(wf0[f] * sum(abs2, PT.model_rows(pr, f, j, i)) for f in 1:n1-1, j in 1:ny, i in 1:nx))
        gr = similar(dv); PT.wgrad!(pr, gr)
        Φp = Φx(shift(1e-5)...); Φm = Φx(shift(-1e-5)...); F(u, c)
        grel = abs((Φp - Φm) / 2e-5 - 2 * sum(gr .* dv)) / abs(2 * sum(gr .* dv))
        @test grel < 1e-5
        @info "reliability: Jacobian" name rel dot wrel arel sym grel R_range = extrema(R)
    end

    @testset "column blocks: exact diagonal blocks ($name)" for (name, cs, prm) in cases
        pr, u, c, _ = problem(; cs..., rel = relp(cs), precond = :block, prm...)
        @test pr.prec == :block
        PT.setprec!(pr)
        n1 = pr.n1; e = zeros(n1, ny, nx); out = similar(e); eb = 0.0
        for (j, i) in ((1, 1), (ny, nx), (5, 6), (ny, 1), (1, nx))
            A = zeros(n1, n1)
            for m in 1:n1
                fill!(e, 0.0); e[m, j, i] = 1.0; PT.Aop!(pr, out, e); A[:, m] = out[:, j, i]
            end
            L = LowerTriangular(pr.blk[:, :, j, i])
            eb = max(eb, maximum(abs, L * L' .- A) / maximum(abs, A))
        end
        @info "reliability: column blocks" name eb
        @test eb <= 1e-10
    end

    @testset "Fourier preconditioner inverts one mode exactly ($name)" for (name, cs, prm) in cases
        # horizontally uniform T and field: the operator is diagonal in the horizontal modes and equals the layer-median
        # preconditioner there; R_f² scales each layer's coefficients exactly
        lT = repeat(fx.lnT[:, 1, 1], 1, ny, nx); B0 = zeros(size(lT)); Bz = fill(0.02, size(lT))
        pr, u, c, _ = problem(; cs..., rel = relp(cs), lT = lT, B = (B0, B0, Bz), noise = kc -> 0.02 .* reshape(sin.(1:nt-kc), :, 1, 1), prm...)
        PT.setprec!(pr)
        n1 = pr.n1; rng = MersenneTwister(5); r = randn(rng, n1); q = randn(rng, n1)
        v = [r[m] * cos(2π * (i - 1) / nx) + q[m] * sin(4π * (j - 1) / ny) for m in 1:n1, j in 1:ny, i in 1:nx]
        Av = similar(v); PT.Aop!(pr, Av, v)
        x = similar(v); PT.Minv!(pr, x, Av)
        err = maximum(abs, x .- v) / maximum(abs, v)
        @info "reliability: Fourier single mode, M⁻¹A v − v" name err
        @test err <= 1e-6
    end

    args(u, z) = (par, tab, g, fx.lt, fx.lnT, fx.Bx, fx.By, fx.Bz, copy(u), copy(z), dx, dy)
    lnP, z0, _ = PT.column_hse_tau(par, fx.lt, fx.lnT, fx.Bx, fx.By, fx.Bz, tab, g)

    @testset "none and R_min = 1: bit-identical solves ($name)" for (name, prm) in (("consistent", con), ("frozen", hyb))
        kw = (balance_model = :anisotropic, stop = :gn, max_steps = 30, gn_tol = 1e-5, prm...)
        a = PT.solve_tau(args(lnP, z0)...; kw...)
        b = PT.solve_tau(args(lnP, z0)...; kw..., reliability = :none)
        lg = String[]
        c1 = PT.solve_tau(args(lnP, z0)...; kw..., reliability = :logistic, reliability_logtau_c = LTC, reliability_min = 1.0,
                          logf = s -> push!(lg, s))
        for r in (b, c1)
            @test r[1] == a[1] && r[2] == a[2] && r[3] == a[3] && r[4] == a[4] && r[5] == a[5] && r[7].work.cg == a[7].work.cg
            @test r[7].rms == a[7].rms
        end
        @test !haskey(a[7].weights, :rel) && !haskey(b[7].weights, :rel)
        @test c1[7].weights.rel == ones(c1[7].weights.n1 - 1) && c1[7].weights.rel_par == [LTC, 3.0, 1.0]
        @test c1[7].weights.wf == a[7].weights.wf
        @test any(s -> occursin("reliability: logistic", s), lg)
    end

    # small R_min slows the solves: on this cube (gn_tol 1e-4, 200 steps; default / lm = gain, forcing = ew, precond = switch)
    # cut −4, log10 τ_c −2: none converges in 6 / 8 steps, R_min 0.1 in 21 / 26, R_min 1e-3 and 1e-6 do not (decrement
    # 0.06 / 0.003 at step 200, Φ/Φ₀ 0.025 / 0.015); no cut, τ_c −5.5, R_min 1e-6: Φ/Φ₀ 1.1e-2 / 1.2e-2, decrement 0.034 /
    # 0.0071, as none (1.2e-2 / 1.7e-3, decrement 0.65 / 0.048). Tested: a cut solve with R_min 0.1 converges, the no-cut
    # solve with the defaults descends monotonically to Φ < 0.05 Φ₀
    @testset "solves with the reliability: cut converges, no cut descends; restarts with the weights" begin
        Φc = Float64[]
        rc = PT.solve_tau(args(lnP, z0)...; balance_model = :anisotropic, con..., reliability = :logistic, reliability_logtau_c = LTC,
                          reliability_min = 0.1, stop = :gn, gn_tol = 1e-4, max_steps = 80, on_step = (s, u, z, i) -> push!(Φc, i.phi))
        @info "cut −4 solve with the reliability (τ_c $LTC, R_min 0.1)" rc[3] rc[4] rc[5] rc[7].work.cg rc[7].reason rc[7].gn_decrement
        @test rc[7].reason == :converged && rc[7].gn_decrement < 1e-4 && all(diff(vcat(rc[3], Φc)) .< 0)
        Φs = Float64[]; lg = String[]
        kw = (balance_model = :anisotropic, con..., reliability = :logistic, stop = :gn, gn_tol = 1e-4)
        r = PT.solve_tau(args(lnP, z0)...; logtau_cut = NOCUT, kw..., max_steps = 80, height_reference = :auto,
                         on_step = (s, u, z, i) -> push!(Φs, i.phi), logf = s -> push!(lg, s))
        w = r[7].weights
        @info "no-cut solve with the reliability (τ_c −5.5, p 3, R_min 1e-6)" r[3] r[4] r[5] r[7].work.cg r[7].reason r[7].gn_decrement filter(s -> occursin("reliability", s), lg)
        @test r[7].reason in (:converged, :max_steps)
        @test all(diff(vcat(r[3], Φs)) .< 0) && r[4] < 0.05 * r[3]
        @test any(s -> occursin("height reference: tau1", s), lg)
        R = PT.reliability_factors(fx.lt, 2, nt - 1, -5.5, 3.0, 1e-6)
        @test w.rel == R && w.rel_par == [-5.5, 3.0, 1e-6]
        # the RMS normaliser W = 3 Σ wf R² per column
        @test r[7].rms ≈ sqrt(r[4] / (3 * sum(w.wf .* R .^ 2) * ny * nx)) rtol = 1e-14
        # the solution under its own objective (weights reused): Φ again; refused under other settings
        r2 = PT.solve_tau(args(r[1], r[2])...; logtau_cut = NOCUT, kw..., max_steps = 0, weights = w)
        @test r2[3] ≈ r[4] rtol = 1e-10
        @test_throws ErrorException PT.solve_tau(args(lnP, z0)...; logtau_cut = NOCUT, kw..., reliability_p = 2.0, max_steps = 0, weights = w)
        @test_throws ErrorException PT.solve_tau(args(lnP, z0)...; logtau_cut = NOCUT, kw..., reliability = :none, max_steps = 0, weights = w)
        wn = PT.solve_tau(args(lnP, z0)...; logtau_cut = NOCUT, kw..., reliability = :none, max_steps = 0)[7].weights
        @test_throws ErrorException PT.solve_tau(args(lnP, z0)...; logtau_cut = NOCUT, kw..., max_steps = 0, weights = wn)
    end

    @testset "checkpoint and resume with the reliability (embedded API, $hr)" for hr in (:cut, :tau1)
        cut = hr == :cut ? -4.0 : NOCUT
        o = H.PoissonTauOptions(; logtau_cut = cut, gn_tol = 1e-10, balance_model = :anisotropic, con..., reliability = :logistic,
                                reliability_logtau_c = hr == :cut ? LTC : -5.5, max_steps = 6)
        mk(o) = H.prepare_embedded(comm, :mhs_poisson_ltau; axis = fx.lt, x = fx.x, y = fx.y, eos = tab, g = g,
                                   column = H.ColumnTauOptions(align = "ptot"), poisson = o)
        solve(o; kw...) = (ws = mk(o); r = H.snapshot(H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; kw...)); H.free_embedded!(ws); r)
        sts = Dict{Int,Any}(); phis = Dict{Int,Float64}()
        a = solve(o; checkpoint = (every = 1, stop = "", write = d -> (phis[d.step] = d.phi; sts[d.step] = deepcopy(d))))
        @test a.status.valid && a.status.steps > 3 && a.status.stats["height_reference"] == String(hr)
        d = sts[3]; @test haskey(d.weights, :rel)
        p2 = Dict{Int,Float64}()
        r = solve(o; start = :given, start_state = (lnP = copy(d.u), z = copy(d.z)), resume = d,
                  checkpoint = (every = 1, stop = "", write = d -> (p2[d.step] = d.phi)))
        @test r.lnP == a.lnP && r.z == a.z && r.status.phi == a.status.phi && r.status.steps == a.status.steps
        @test all(p2[s] == phis[s] for s in keys(p2)) && !isempty(p2)
        o2 = H.PoissonTauOptions(; logtau_cut = cut, gn_tol = 1e-10, balance_model = :anisotropic, con..., reliability = :logistic,
                                 reliability_logtau_c = -3.0, max_steps = 6)
        ws = mk(o2)
        @test_throws Exception H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; start = :given,
                                                 start_state = (lnP = copy(d.u), z = copy(d.z)), resume = d)
        H.free_embedded!(ws)
    end

    @testset "driver: checkpoint file, resume, refusals" begin
        mktempdir() do d
            inp = joinpath(d, "in.h5")
            h5open(inp, "w") do f
                f["log10tau500"] = fx.lt; f["x"] = fx.x; f["y"] = fx.y
                f["temperature"] = exp.(fx.lnT); f["B_x"] = fx.Bx; f["B_y"] = fx.By; f["B_z"] = fx.Bz
            end
            function runc(name; steps = 6, extra = "")
                out = joinpath(d, "$name.h5"); cfg = joinpath(d, "$name.toml")
                write(cfg, """
                    [run]
                    mode = "mhs-poisson-ltau"
                    output = "$out"
                    overwrite = true
                    [input]
                    file = "$inp"
                    [physics]
                    g = $g
                    [eos]
                    table_file = "$ETABLE"
                    [tau_grid]
                    align = "ptot"
                    [poisson]
                    logtau_cut = -4.0
                    max_steps = $steps
                    gn_tol = 1e-10
                    balance_model = "anisotropic"
                    aniso_beta_star = $βm
                    aniso_eps = 0.3
                    beta_update = "consistent"
                    $extra
                    """)
                b0 = BLAS.get_num_threads()
                code = try
                    cd(() -> H.run_config(cfg), joinpath(@__DIR__, ".."))
                finally
                    BLAS.set_num_threads(b0)
                end
                return code, out
            end
            at(p, kk) = h5open(f -> read(attributes(f)[kk]), p)
            rd(p, nm) = h5open(f -> read(f[nm]), p)
            rl = "reliability = \"logistic\"\nreliability_logtau_c = $LTC"
            ra, oa = runc("a"; extra = rl)
            rb, ob = runc("b"; steps = 3, extra = rl * "\ncheckpoint_every = 3")
            ck = H.checkpoint_path(ob)
            @test ra in (0, 2) && rb == 2 && isfile(ck)
            @test at(ck, "ckpt_opt_reliability") == "logistic" && at(ck, "ckpt_opt_reliability_logtau_c") == LTC
            @test rd(ck, "checkpoint/rel_par") == [LTC, 3.0, 1e-6] && length(rd(ck, "checkpoint/rel")) == length(rd(ck, "checkpoint/wf"))
            rr, or = runc("r"; extra = rl * "\nstart_file = \"$ck\"\nresume = true")
            @test rr == ra && at(or, "steps") == at(oa, "steps") && at(or, "phi_end") == at(oa, "phi_end")
            @test rd(or, "tau_grid/z_m") == rd(oa, "tau_grid/z_m") && rd(or, "tau_grid/Pgas") == rd(oa, "tau_grid/Pgas")
            res(extra) = first(runc("bad"; extra = extra * "\nstart_file = \"$ck\"\nresume = true"))
            @test res("") == 4                                                   # without the reliability
            @test res("reliability = \"logistic\"") == 4                          # another τ_c (the default −5.5)
            @test res(rl * "\nreliability_p = 2.0") == 4
            @test res(rl * "\nreliability_min = 1e-3") == 4
            bad = joinpath(d, "badck.h5"); cp(ck, bad; force = true)
            h5open(f -> HDF5.delete_object(f, "checkpoint/rel"), bad, "r+")
            @test first(runc("bad"; extra = rl * "\nstart_file = \"$bad\"\nresume = true")) == 4
            # a checkpoint without the reliability resumes as before (none) and is refused with it
            _, on = runc("n"; steps = 2, extra = "checkpoint_every = 2")
            @test first(runc("nr"; extra = "start_file = \"$(H.checkpoint_path(on))\"\nresume = true")) in (0, 2)
            @test first(runc("nb"; extra = rl * "\nstart_file = \"$(H.checkpoint_path(on))\"\nresume = true")) == 4
            # a checkpoint written before the keys existed (no ckpt_opt_reliability*): taken as none
            old = joinpath(d, "oldck.h5"); cp(H.checkpoint_path(on), old; force = true)
            h5open(old, "r+") do f
                for k in ("reliability", "reliability_logtau_c", "reliability_p", "reliability_min")
                    HDF5.delete_attribute(f, "ckpt_opt_$k")
                end
            end
            @test first(runc("or"; extra = "start_file = \"$old\"\nresume = true")) in (0, 2)
            @test first(runc("ob"; extra = rl * "\nstart_file = \"$old\"\nresume = true")) == 4
        end
    end

    @testset "refusals and options" begin
        lt = fx.lt; lm0 = fx.lt .+ 1.0
        msg = "reliability is implemented for the hybrid model only (balance_model = anisotropic, aniso_eps > 0)"
        for kw in ((balance_model = :suppressed,), (balance_model = :anisotropic, aniso_eps = 0.0), (balance_model = :full,),
                   (balance_model = :legacy,))
            @test_throws H.InvalidInput PT.solve_tau(args(lnP, z0)...; kw..., reliability = :logistic)
            @test msg in H.option_errors(H.PoissonTauOptions(; kw..., reliability = :logistic), lt)
        end
        ok = (balance_model = :anisotropic, aniso_eps = 0.1, reliability = :logistic)
        @test isempty(H.option_errors(H.PoissonTauOptions(; ok...), lt))
        @test isempty(H.option_errors(H.PoissonTauOptions(; ok..., beta_update = :consistent), lt))
        # the mass axis: refused
        lnPm, z0m, _ = PT.column_hse_tau(par, lm0, fx.lnT, fx.Bx, fx.By, fx.Bz, tab, g; mass = true)
        @test_throws H.InvalidInput PT.solve_tau(par, tab, g, lm0, fx.lnT, fx.Bx, fx.By, fx.Bz, lnPm, z0m, dx, dy; logtau_cut = -1.5,
                                                 mass = true, ok...)
        @test any(occursin("log10 τ axis only", e) for e in H.option_errors(H.PoissonMassOptions(; logm_cut = -1.5, ok...), lm0))
        @test isempty(H.option_errors(H.PoissonMassOptions(; logm_cut = -1.5, balance_model = :anisotropic, aniso_eps = 0.1), lm0))
        # parameters
        for (kw, m) in (((reliability_p = 0.0,), "reliability_p"), ((reliability_p = -1.0,), "reliability_p"),
                        ((reliability_p = Inf,), "reliability_p"), ((reliability_min = 0.0,), "reliability_min"),
                        ((reliability_min = 1.5,), "reliability_min"), ((reliability_logtau_c = Inf,), "reliability_logtau_c"),
                        ((reliability_logtau_c = NaN,), "reliability_logtau_c"), ((reliability = :other,), "reliability must be"))
            @test_throws H.InvalidInput PT.solve_tau(args(lnP, z0)...; ok..., kw...)
            @test any(occursin(m, e) for e in H.option_errors(H.PoissonTauOptions(; ok..., kw...), lt))
        end
        @test isempty(H.option_errors(H.PoissonTauOptions(; ok..., reliability_min = 1.0), lt))
        # the parameters are not checked while the reliability is off
        @test isempty(H.option_errors(H.PoissonTauOptions(; reliability_p = -1.0), lt))
        # config: hashed only when set
        base = "[run]\nmode=\"mhs-poisson-ltau\"\noutput=\"a\"\n[input]\nfile=\"f\"\n[poisson]\nlogtau_cut=-4.0\n"
        c0 = H.parse_config(base)
        @test c0.poisson.reliability == "none" && c0.poisson.reliability_logtau_c == -5.5 && c0.poisson.reliability_p == 3.0 &&
              c0.poisson.reliability_min == 1e-6
        @test H.config_hash(H.parse_config(base * "reliability=\"none\"\nreliability_logtau_c=-5.5\nreliability_p=3.0\nreliability_min=1e-6\n")) ==
              H.config_hash(c0)
        hy = "balance_model=\"anisotropic\"\naniso_eps=0.1\n"
        @test H.config_hash(H.parse_config(base * hy * "reliability=\"logistic\"\n")) != H.config_hash(H.parse_config(base * hy))
        @test H.config_hash(H.parse_config(base * hy * "reliability=\"logistic\"\nreliability_p=2.0\n")) !=
              H.config_hash(H.parse_config(base * hy * "reliability=\"logistic\"\n"))
    end

    @testset "no allocation per operator application" begin
        function allocs(pr, u, c)
            v = 0.01 .* randn(MersenneTwister(3), size(pr.Rx)); o = similar(v); jx, jy, jz = similar(v), similar(v), similar(v)
            h = ntuple(_ -> similar(v), 4)
            PT.setprec!(pr)
            for _ in 1:2
                PT.Aop!(pr, o, v); PT.Minv!(pr, o, v); PT.Jbal!(pr, jx, jy, jz, v); PT.evaluate!(pr, u, c)
                PT.JTfull!(pr, o, jx, jy, jz, h...); PT.wgrad!(pr, o)
            end
            (A = @allocated(PT.Aop!(pr, o, v)), M = @allocated(PT.Minv!(pr, o, v)), J = @allocated(PT.Jbal!(pr, jx, jy, jz, v)),
             JT = @allocated(PT.JTfull!(pr, o, jx, jy, jz, h...)), E = @allocated(PT.evaluate!(pr, u, c)), G = @allocated(PT.wgrad!(pr, o)))
        end
        n = allocs(problem(; con...)[1:3]...); l = allocs(problem(; con..., rel = (LTC, 3.0, 1e-6))[1:3]...)
        pb = problem(; con..., rel = (LTC, 3.0, 1e-6), precond = :block); pb[1].mlm = 0.3; lb = allocs(pb[1:3]...)
        @info "bytes per call (consistent without and with the reliability, with column blocks)" n l lb
        for k in (:A, :M, :J, :JT, :E, :G)
            @test getproperty(l, k) == getproperty(n, k)
        end
        @test lb.A == n.A && lb.J == n.J && lb.E == n.E && lb.G == n.G
    end
end

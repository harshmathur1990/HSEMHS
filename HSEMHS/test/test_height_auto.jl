# height_reference = :auto (the default): the τ = 1 anchor (:tau1) for runs without a cut (k_c ≤ 2, only the top level
# fixed), the cut anchor otherwise (bit-identical to an explicit :cut). In the no-cut configuration with the τ = 1 anchor:
# the Jacobian against central differences and the dot test (legacy Jop!/JTop!; hybrid with beta_update = consistent:
# Jfull!/Jm!/Jb!, JTfull!), the column blocks exact, the Fourier preconditioner exact on one mode of a uniform cube; a
# checkpoint resumed equals the uninterrupted solve; a start file of a cut solve restarted without a cut keeps its z(τ = 1).

@isdefined(ETABLE) || include("embedded_helpers.jl")

@testset "height reference auto" begin
    comm = MPI.COMM_WORLD
    tab = H.load_table(ETABLE)
    fx = load_tau_fixture("11x12", Colon())
    g = 274.0; nt, ny, nx = size(fx.lnT)
    par = H.slab_par(comm, nx, ny, nt)
    dx = fx.x[2] - fx.x[1]; dy = fx.y[2] - fx.y[1]
    PT = H.PoissonTau
    NOCUT = fx.lt[2]                                           # the cut at level 2: only the top level fixed
    k0 = argmin(abs.(fx.lt))
    mk(o) = H.prepare_embedded(comm, :mhs_poisson_ltau; axis = fx.lt, x = fx.x, y = fx.y, eos = tab, g = g,
                               column = H.ColumnTauOptions(align = "ptot"), poisson = o)
    solve(o; kw...) = (ws = mk(o); r = H.snapshot(H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; kw...)); H.free_embedded!(ws); r)

    @testset "resolution" begin
        @test H.PoissonTauOptions().height_reference == :auto
        @test PT.resolve_reference(:auto, 1) == :tau1 && PT.resolve_reference(:auto, 2) == :tau1 && PT.resolve_reference(:auto, 3) == :cut
        @test PT.resolve_reference(:cut, 2) == :cut && PT.resolve_reference(:tau1, 40) == :tau1
        @test isempty(H.option_errors(H.PoissonTauOptions(logtau_cut = NOCUT), fx.lt))
        @test H.cut_levels(H.PoissonTauOptions(logtau_cut = NOCUT), fx.lt)[1] == 2
        a = solve(H.PoissonTauOptions(logtau_cut = NOCUT, max_steps = 3))
        @test a.status.stats["height_reference"] == "tau1"
        r = solve(H.PoissonTauOptions(logtau_cut = NOCUT, max_steps = 3); record = true)   # the adjoint's unknowns: the cut
        @test r.status.stats["height_reference"] == "cut"
        # a real cut: auto is the cut anchor, bit-identical to an explicit :cut
        b = solve(H.PoissonTauOptions(logtau_cut = -4.0, max_steps = 8)); c = solve(H.PoissonTauOptions(logtau_cut = -4.0, max_steps = 8, height_reference = :cut))
        @test b.status.stats["height_reference"] == "cut"
        @test b.lnP == c.lnP && b.z == c.z && b.status.phi == c.status.phi && b.status.steps == c.status.steps
        base = "[run]\nmode=\"mhs-poisson-ltau\"\noutput=\"a\"\n[input]\nfile=\"f\"\n[poisson]\nlogtau_cut=-4.0\n"
        c0 = H.parse_config(base)
        @test c0.poisson.height_reference == "auto"
        @test H.config_hash(H.parse_config(base * "height_reference=\"auto\"\n")) == H.config_hash(c0)
        @test H.config_hash(H.parse_config(base * "height_reference=\"cut\"\n")) == H.config_hash(c0)   # the former default
        @test H.config_hash(H.parse_config(base * "height_reference=\"tau1\"\n")) != H.config_hash(c0)
    end

    # the no-cut problem with the τ = 1 anchor, as solve_tau sets it up (weights, face data at the start)
    function problem(bm; noise = 0.02, lT = fx.lnT, B = (fx.Bx, fx.By, fx.Bz), tau1 = true, prm...)
        lnP, z0, _ = PT.column_hse_tau(par, fx.lt, lT, B..., tab, g)
        pr, c = PT.tp_setup(par, tab, g, fx.lt, lT, B..., z0, dx, dy; logtau_cut = NOCUT, balance_model = bm, prm...)
        @assert pr.kc == 2 && PT.resolve_reference(:auto, pr.kc) == :tau1
        u = copy(lnP)
        noise isa Real ? (@views u[pr.kc+1:end, :, :] .+= noise .* randn(MersenneTwister(11), nt - pr.kc, ny, nx)) :
                         (@views u[pr.kc+1:end, :, :] .+= noise)
        PT.evaluate!(pr, u, c)
        tau1 && (pr.kref = max(k0, pr.kc); c = pr.z[pr.kref, :, :])
        PT.evaluate!(pr, u, c); PT.tp_weights!(pr, g, dx)
        PT.faces(pr) && PT.face_scales!(pr); PT.withM(pr) && PT.face_fields!(pr, u)
        PT.evaluate!(pr, u, c)
        return pr, u, c
    end
    pβ, _, _ = problem(:anisotropic)
    βm = median(filter(isfinite, vec(pβ.beta[1:end-1, :, :])))
    hyb = (aniso_beta_star = βm, aniso_eps = 0.3, beta_update = :consistent)
    models = (("legacy", :legacy, NamedTuple()), ("hybrid consistent", :anisotropic, hyb))
    P⊥(b, v) = v .- (b' * v) .* b
    function rows_lin(pr, f, j, i, dr, dm, db)
        b = [pr.bfx[f, j, i], pr.bfy[f, j, i], pr.bfz[f, j, i]]; α = pr.mal[f, j, i]; e = pr.mee[f, j, i]
        R = [pr.Fx[f, j, i], pr.Fy[f, j, i], pr.Fz[f, j, i]]; G = R .- [pr.Mx[f, j, i], pr.My[f, j, i], pr.Mz[f, j, i]]
        return vcat(b' * dr, α .* P⊥(b, dr) .+ pr.mad[f, j, i] * db .* P⊥(b, R), e .* P⊥(b, dr .- dm) .+ pr.med[f, j, i] * db .* P⊥(b, G))
    end
    allrows(pr) = reduce(vcat, [PT.model_rows(pr, f, j, i) for f in 1:pr.n1-1, j in 1:ny, i in 1:nx])

    @testset "Jacobian and dot test, no cut, τ = 1 anchor ($name)" for (name, bm, prm) in models
        pr, u, c = problem(bm; prm...)
        kc, n1 = pr.kc, pr.n1
        @test pr.kref == k0 > kc
        rng = MersenneTwister(7)
        dv = 0.01 .* randn(rng, size(pr.Rx)); dv[1, :, :] .= 100.0 .* randn(rng, ny, nx)
        ε = 1e-4
        shift(s) = (v = copy(u); @views v[kc+1:nt, :, :] .+= s .* dv[2:end, :, :]; (v, c .+ s .* dv[1, :, :]))
        local R, Jv, out, lhs
        if bm == :legacy
            R = (u, c) -> (PT.evaluate!(pr, u, c); vcat(vec(pr.Rx), vec(pr.Ry), vec(pr.Rz[1:n1-1, :, :])))
            R(u, c)
            jx, jy, jz = similar(dv), similar(dv), similar(dv); PT.Jop!(pr, jx, jy, jz, dv)
            Jv = vcat(vec(jx), vec(jy), vec(jz[1:n1-1, :, :]))
            wx, wy, wz = randn(rng, size(dv)), randn(rng, size(dv)), randn(rng, size(dv)); wz[n1, :, :] .= 0
            out = similar(dv); PT.JTop!(pr, out, wx, wy, wz)
            lhs = sum(jx .* wx) + sum(jy .* wy) + sum(jz .* wz)
        else
            R = (u, c) -> (PT.evaluate!(pr, u, c); allrows(pr))
            R(u, c)
            J = ntuple(_ -> similar(dv), 7)
            PT.Jfull!(pr, J[1], J[2], J[3], dv); PT.Jm!(pr, J[4], J[5], J[6]); PT.Jb!(pr, J[7])
            Jv = reduce(vcat, [rows_lin(pr, f, j, i, [J[1][f, j, i], J[2][f, j, i], J[3][f, j, i]],
                                        [J[4][f, j, i], J[5][f, j, i], J[6][f, j, i]], J[7][f, j, i]) for f in 1:n1-1, j in 1:ny, i in 1:nx])
            W = ntuple(_ -> randn(rng, size(dv)), 7); foreach(w -> w[n1, :, :] .= 0, W)
            out = similar(dv); PT.JTfull!(pr, out, W...)
            lhs = sum(sum(J[a] .* W[a]) for a in 1:7)
        end
        rhs = sum(dv .* out)
        dot = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
        fd = (R(shift(ε)...) .- R(shift(-ε)...)) ./ 2ε; R(u, c)
        rel = norm(fd .- Jv) / norm(Jv)
        # the gradient of Φ/2 (wgrad!) against central differences of Φ
        gr = similar(dv); PT.wgrad!(pr, gr)
        Φp = PT.evaluate!(pr, shift(1e-5)...)[1]; Φm = PT.evaluate!(pr, shift(-1e-5)...)[1]; PT.evaluate!(pr, u, c)
        grel = abs((Φp - Φm) / 2e-5 - 2 * sum(gr .* dv)) / abs(2 * sum(gr .* dv))
        @info "no cut, τ = 1 anchor: Jacobian" name rel dot grel
        @test rel < 1e-5 && dot <= 1e-10 && grel < 1e-5          # grel: central differences of Φ at step 1e-5
    end

    @testset "column blocks exact, no cut, τ = 1 anchor ($name)" for (name, bm, prm) in models
        pr, u, c = problem(bm; precond = :block, prm...)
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
        @info "no cut, τ = 1 anchor: column blocks" name eb
        @test eb <= 1e-10
    end

    @testset "Fourier preconditioner inverts one mode exactly, no cut, τ = 1 anchor ($name)" for (name, bm, prm) in models
        # horizontally uniform T and field (no current): the layer medians are the values, the operator is diagonal in the
        # horizontal Fourier modes and equals the preconditioner there: M⁻¹ A v = v
        lT = repeat(fx.lnT[:, 1, 1], 1, ny, nx); B0 = zeros(size(lT)); Bz = fill(0.02, size(lT))
        # without a cut the top layers make the layer-median operator ill-conditioned, factored with a small δ diag(B) added
        # (`setprec!`): exact to that δ, as with the cut anchor (compared)
        function fourier_err(tau1)
            pr, u, c = problem(bm; lT = lT, B = (B0, B0, Bz), noise = 0.02 .* reshape(sin.(1:nt-2), :, 1, 1), tau1 = tau1, prm...)
            PT.setprec!(pr)
            n1 = pr.n1; rng = MersenneTwister(5); r = randn(rng, n1); q = randn(rng, n1)
            v = [r[m] * cos(2π * (i - 1) / nx) + q[m] * sin(4π * (j - 1) / ny) for m in 1:n1, j in 1:ny, i in 1:nx]
            Av = similar(v); PT.Aop!(pr, Av, v)
            x = similar(v); PT.Minv!(pr, x, Av)
            return maximum(abs, x .- v) / maximum(abs, v)
        end
        err = fourier_err(true); errc = fourier_err(false)
        @info "no cut: Fourier single mode, M⁻¹A v − v (τ = 1 anchor, cut anchor)" name err errc
        @test err <= 1e-6 && errc <= 1e-6
    end

    @testset "checkpoint and resume, no cut, τ = 1 anchor by default ($name)" for (name, bm, prm) in models
        o = H.PoissonTauOptions(; logtau_cut = NOCUT, gn_tol = 1e-10, balance_model = bm, prm..., max_steps = 6)
        sts = Dict{Int,Any}(); phis = Dict{Int,Float64}()
        ck = (every = 1, stop = "", write = d -> (phis[d.step] = d.phi; sts[d.step] = deepcopy(d)))
        a = solve(o; checkpoint = ck)
        @test a.status.valid && a.status.stats["height_reference"] == "tau1" && a.status.steps > 3
        d = sts[3]; @test d.kref == k0
        p2 = Dict{Int,Float64}()
        r = solve(o; start = :given, start_state = (lnP = copy(d.u), z = copy(d.z)), resume = d,
                  checkpoint = (every = 1, stop = "", write = d -> (p2[d.step] = d.phi)))
        @info "no cut, τ = 1 anchor: resumed vs uninterrupted" name maximum(abs, r.z .- a.z)
        @test r.lnP == a.lnP && r.z == a.z && r.status.phi == a.status.phi && r.status.steps == a.status.steps
        @test all(p2[s] == phis[s] for s in keys(p2)) && !isempty(p2)
    end

    @testset "start file of a cut solve, restarted without a cut, keeps z(τ = 1)" begin
        f = solve(H.PoissonTauOptions(logtau_cut = -4.0, max_steps = 60, gn_tol = 1e-7))
        @test f.status.valid && f.status.stats["height_reference"] == "cut"
        args = (par, tab, g, fx.lt, fx.lnT, fx.Bx, fx.By, fx.Bz)
        st(hr; ga = true) = PT.solve_tau(args..., copy(f.lnP), copy(f.z), dx, dy; logtau_cut = NOCUT, max_steps = 0,
                                         height_reference = hr, given_anchor = ga)
        za = st(:auto)[2]; zc = st(:cut)[2]; zt = st(:tau1; ga = false)[2]
        dza = maximum(abs, za[k0, :, :] .- f.z[k0, :, :])
        @info "no-cut restart from a cut −4 solution: z(τ = 1) start − file [km]" auto = dza / 1e3 cut_median = median(zc[k0, :, :] .- f.z[k0, :, :]) / 1e3 tau1_integrated_median = median(zt[k0, :, :] .- f.z[k0, :, :]) / 1e3
        @test za[k0, :, :] == f.z[k0, :, :]                     # exactly the file's heights at τ = 1
        @test abs(fx.lt[k0]) < 1e-12                           # the level at τ = 1: z_tau1 is z there
        @test maximum(abs, zc[k0, :, :] .- f.z[k0, :, :]) > 1e3  # the top anchor moves them (the defect)
        # through the driver API: the given start with the default (auto) anchor; Φ₀ is the state's, z(τ=1) after the solve close
        r = solve(H.PoissonTauOptions(logtau_cut = NOCUT, max_steps = 60, gn_tol = 1e-7); start = :given,
                  start_state = (lnP = copy(f.lnP), z = copy(f.z)))
        @test r.status.valid && r.status.stats["height_reference"] == "tau1"
        @info "no-cut restart: z(τ = 1) after the solve − file [km]" median(r.z_tau1 .- f.z_tau1) / 1e3 maximum(abs, r.z_tau1 .- f.z_tau1) / 1e3
    end
end

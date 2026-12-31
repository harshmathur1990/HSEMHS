# balance_model = :suppressed and :anisotropic of mhs-poisson-ltau, -logm: constant per-face maps of (r̃, M̃), M̃ = s_f
# (e^−u L)‾, with b_f and β_f frozen at the start. The JVP of (r̃, M̃) against central differences, the dot test, Aop! =
# JᵀWKJ + ereg and the gradient against differences of Φ; the column blocks are the operator's diagonal blocks; the
# limits (f ≡ 1 and w ≡ 1 are :full, ε = 0 is :anisotropic, w = 0 leaves the field-aligned row, with ε = 1 also P⊥G);
# b·L = 0 on the levels; solves converge on the structured cube; weights carry the field data; options and allocations.

@isdefined(ETABLE) || include("embedded_helpers.jl")

@testset "balance models suppressed and anisotropic" begin
    comm = MPI.COMM_WORLD
    tab = H.load_table(ETABLE)
    fx = load_tau_fixture("11x12", Colon())
    g = 274.0; nt, ny, nx = size(fx.lnT)
    par = H.slab_par(comm, nx, ny, nt)
    dx = fx.x[2] - fx.x[1]; dy = fx.y[2] - fx.y[1]
    PT = H.PoissonTau
    lm0 = fx.lt .+ 1.0
    kref(lt, mass) = argmin(abs.(lt .- (mass ? 1.5 : 0.0)))
    # (pr, u, c) of balance model `bm` at a state off the column HSE, weights, face scales and field data formed there
    function problem(bm; mass = false, hr = :cut, noise = 0.02, prm...)
        lt = mass ? lm0 : fx.lt
        lnP, z0, _ = PT.column_hse_tau(par, lt, fx.lnT, fx.Bx, fx.By, fx.Bz, tab, g; mass = mass)
        pr, c = PT.tp_setup(par, tab, g, lt, fx.lnT, fx.Bx, fx.By, fx.Bz, z0, dx, dy; logtau_cut = mass ? -1.5 : -4.0,
                            mass = mass, balance_model = bm, prm...)
        u = copy(lnP)
        @views u[pr.kc+1:end, :, :] .+= noise .* randn(MersenneTwister(11), nt - pr.kc, ny, nx)
        PT.evaluate!(pr, u, c)
        hr == :tau1 && (pr.kref = kref(lt, mass); c = pr.z[pr.kref, :, :])
        PT.evaluate!(pr, u, c); PT.tp_weights!(pr, g, dx)
        PT.faces(pr) && PT.face_scales!(pr)
        PT.withM(pr) && PT.face_fields!(pr, u)
        PT.evaluate!(pr, u, c)
        return pr, u, c
    end
    # β* at the fixture's median face β (its field is weak: the defaults leave the maps ≈ :full)
    pβ, _, _ = problem(:anisotropic)
    βs = filter(isfinite, vec(pβ.beta[1:end-1, :, :])); βm = median(βs)
    @info "face β of the 11×12 fixture" quantiles = quantile(βs, [0.01, 0.1, 0.5, 0.9, 0.99]) finite = length(βs)
    models = (("suppressed", :suppressed, (suppress_beta_star = βm,)),
              ("anisotropic", :anisotropic, (aniso_beta_star = βm, aniso_eps = 0.0)),
              ("hybrid", :anisotropic, (aniso_beta_star = βm, aniso_eps = 0.3)))

    @testset "Jacobian ($name, $(mass ? "mass" : "τ") axis, height_reference $hr)" for (name, bm, prm) in models,
            (mass, hr) in ((false, :cut), (false, :tau1), (true, :cut), (true, :tau1))
        pr, u, c = problem(bm; mass = mass, hr = hr, prm...)
        kc, n1 = pr.kc, pr.n1
        @test 0 < count(<(1), pr.mal[1:n1-1, :, :]) + count(<(0), pr.mcc[1:n1-1, :, :])     # the maps act
        F(u, c) = (PT.evaluate!(pr, u, c); map(copy, (pr.Fx, pr.Fy, pr.Fz, pr.Mx, pr.My, pr.Mz)))
        for seed in (7, 8)
            rng = MersenneTwister(seed)
            dv = 0.01 .* randn(rng, size(pr.Rx)); dv[1, :, :] .= 100.0 .* randn(rng, ny, nx)
            F(u, c)
            J = ntuple(_ -> similar(dv), 6)
            PT.Jfull!(pr, J[1], J[2], J[3], dv); PT.Jm!(pr, J[4], J[5], J[6])
            ε = 1e-4
            shift(s) = (v = copy(u); @views v[kc+1:nt, :, :] .+= s .* dv[2:end, :, :]; (v, c .+ s .* dv[1, :, :]))
            Fp = F(shift(ε)...); Fm = F(shift(-ε)...); F(u, c)
            fd = ntuple(a -> (Fp[a] .- Fm[a]) ./ 2ε, 6)
            rel = sqrt(sum(sum(abs2, fd[a] .- J[a]) for a in 1:6) / sum(sum(abs2, J[a]) for a in 1:6))
            relM = sqrt(sum(sum(abs2, fd[a] .- J[a]) for a in 4:6) / sum(sum(abs2, J[a]) for a in 4:6))
            @test rel < 1e-5 && relM < 1e-5
            W = ntuple(_ -> randn(rng, size(dv)), 6); foreach(w -> w[n1, :, :] .= 0, W)
            out = similar(dv); PT.JTfull!(pr, out, W...)
            lhs = sum(sum(J[a] .* W[a]) for a in 1:6); rhs = sum(dv .* out)
            dot = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
            @test dot <= 1e-10
            # Aop! = Jᵀ wf K J + ereg, wnorm2 = δ·(JᵀWKJ)δ
            Av = similar(dv); PT.Aop!(pr, Av, dv)
            K = map(copy, J); PT.model_weight!(pr, K...)
            ref = similar(dv); PT.JTfull!(pr, ref, K...); ref .+= pr.ereg .* dv
            arel = maximum(abs, Av .- ref) / maximum(abs, ref)
            @test arel <= 1e-12
            jx, jy, jz = similar(dv), similar(dv), similar(dv); PT.Jbal!(pr, jx, jy, jz, dv)
            @test sum(dv .* Av) ≈ PT.wnorm2(pr, jx, jy, jz) + sum(pr.ereg .* dv .^ 2) rtol = 1e-10
            # the gradient Jᵀ wf K (r̃, M̃) of Φ/2 against central differences of Φ
            gr = similar(dv); PT.wgrad!(pr, gr)
            Φp = PT.evaluate!(pr, shift(1e-5)...)[1]; Φm = PT.evaluate!(pr, shift(-1e-5)...)[1]; PT.evaluate!(pr, u, c)
            grel = abs((Φp - Φm) / 2e-5 - 2 * sum(gr .* dv)) / abs(2 * sum(gr .* dv))
            @test grel < 1e-5
            seed == 7 && @info "model Jacobian" name mass hr rel relM dot arel grel
        end
    end

    @testset "column blocks: exact diagonal blocks ($name, $(mass ? "mass" : "τ") axis, height_reference $hr)" for (name, bm, prm) in models,
            (mass, hr) in ((false, :cut), (true, :tau1))
        pr, u, c = problem(bm; mass = mass, hr = hr, prm...)
        pr.prec = :block; PT.setprec!(pr)
        n1 = pr.n1; e = zeros(n1, ny, nx); out = similar(e); eb = 0.0
        for (j, i) in ((1, 1), (ny, nx), (5, 6), (ny, 1), (1, nx))
            A = zeros(n1, n1)
            for m in 1:n1
                fill!(e, 0.0); e[m, j, i] = 1.0; PT.Aop!(pr, out, e); A[:, m] = out[:, j, i]
            end
            L = LowerTriangular(pr.blk[:, :, j, i])
            eb = max(eb, maximum(abs, L * L' .- A) / maximum(abs, A))
        end
        @info "model column blocks" name mass hr block_rel = eb
        @test eb <= 1e-10
    end

    @testset "limits ($(mass ? "mass" : "τ") axis)" for mass in (false, true)
        pf, u, c = problem(:full; mass = mass); n1 = pf.n1
        rowsum(pr) = [sum(abs2, PT.model_rows(pr, f, j, i)) for f in 1:n1-1, j in 1:ny, i in 1:nx]
        # f ≡ 1: :suppressed is :full, rows and Φ exactly
        ps, _, _ = problem(:suppressed; mass = mass, suppress_beta_star = 1e-300)
        @test all(==(0), ps.mcc[1:n1-1, :, :]) && PT.phi(ps) == PT.phi(pf)
        @test all(PT.model_rows(ps, f, j, i) == PT.model_rows(pf, f, j, i) for f in 1:n1-1, j in 1:ny, i in 1:nx)
        # w ≡ 1, ε = 0: |b·r|² + |P⊥r|² = |r|²; ε = 0 is :anisotropic exactly
        pa, _, _ = problem(:anisotropic; mass = mass, aniso_beta_star = 1e-300, aniso_eps = 0.0)
        @test all(==(1), pa.mal[1:n1-1, :, :])
        @test PT.phi(pa) ≈ PT.phi(pf) rtol = 1e-13
        @test maximum(abs, rowsum(pa) .- rowsum(pf)) <= 1e-12 * maximum(rowsum(pf))
        ph, _, _ = problem(:anisotropic; mass = mass, aniso_beta_star = βm, aniso_eps = 1e-300)   # ε² underflows: ε = 0
        pa2, _, _ = problem(:anisotropic; mass = mass, aniso_beta_star = βm, aniso_eps = 0.0)
        @test PT.phi(ph) == PT.phi(pa2)
        # w → 0 (β* → ∞), ε = 0: only the field-aligned row; ε = 1: |b·r|² + |P⊥G|²
        b(pr, f, j, i) = [pr.bfx[f, j, i], pr.bfy[f, j, i], pr.bfz[f, j, i]]
        r(pr, f, j, i) = [pr.Fx[f, j, i], pr.Fy[f, j, i], pr.Fz[f, j, i]]
        G(pr, f, j, i) = r(pr, f, j, i) .- [pr.Mx[f, j, i], pr.My[f, j, i], pr.Mz[f, j, i]]
        Pp(bb, v) = v .- (bb' * v) .* bb
        p0, _, _ = problem(:anisotropic; mass = mass, aniso_beta_star = 1e300, aniso_eps = 0.0)
        @test all(==(0), p0.mal[1:n1-1, :, :])
        @test all(all(iszero, PT.model_rows(p0, f, j, i)[2:end]) for f in 1:n1-1, j in 1:ny, i in 1:nx)
        @test PT.phi(p0) ≈ sum(p0.wf[f] * (b(p0, f, j, i)' * r(p0, f, j, i))^2 for f in 1:n1-1, j in 1:ny, i in 1:nx) rtol = 1e-12
        p1, _, _ = problem(:anisotropic; mass = mass, aniso_beta_star = 1e300, aniso_eps = 1.0)
        @test all(==(1), p1.mee[1:n1-1, :, :])
        @test PT.phi(p1) ≈ sum(p1.wf[f] * ((b(p1, f, j, i)' * r(p1, f, j, i))^2 + sum(abs2, Pp(b(p1, f, j, i), G(p1, f, j, i))))
                               for f in 1:n1-1, j in 1:ny, i in 1:nx) rtol = 1e-12
        # :suppressed: b·v = b·G̃ + f b·M̃
        sp, _, _ = problem(:suppressed; mass = mass, suppress_beta_star = βm)
        e1 = maximum(abs(b(sp, f, j, i)' * PT.model_rows(sp, f, j, i) - (b(sp, f, j, i)' * G(sp, f, j, i) +
                     (1 + sp.mcc[f, j, i]) * (b(sp, f, j, i)' * (r(sp, f, j, i) .- G(sp, f, j, i)))))
                     for f in 1:n1-1, j in 1:ny, i in 1:nx)
        @test e1 <= 1e-12 * maximum(abs, sp.Fz)
        # b·L = 0 on the levels (L = J × B); at the faces (means of two levels) only approximately
        kc = sp.kc
        lev = [abs(sp.Bx[k, j, i] * sp.Lx[k, j, i] + sp.By[k, j, i] * sp.Ly[k, j, i] + sp.Bz[k, j, i] * sp.Lz[k, j, i]) /
               (hypot(sp.Bx[k, j, i], sp.By[k, j, i], sp.Bz[k, j, i]) * hypot(sp.Lx[k, j, i], sp.Ly[k, j, i], sp.Lz[k, j, i]))
               for k in kc:nt, j in 1:ny, i in 1:nx]
        lev = filter(isfinite, lev)
        fac = filter(isfinite, [abs(b(sp, f, j, i)' * (r(sp, f, j, i) .- G(sp, f, j, i))) / norm(r(sp, f, j, i) .- G(sp, f, j, i))
                                for f in 1:n1-1, j in 1:ny, i in 1:nx])
        @info "field-aligned part of the Lorentz force, |b·L|/|L|" mass levels_max = maximum(lev) faces = quantile(fac, [0.5, 0.9, 0.99, 1.0])
        @test maximum(lev) <= 1e-12
    end

    solve(bm; mass = false, hr = :cut, prm...) = begin
        lt = mass ? lm0 : fx.lt
        lnP, z0, _ = PT.column_hse_tau(par, lt, fx.lnT, fx.Bx, fx.By, fx.Bz, tab, g; mass = mass)
        Φs = Float64[]
        r = PT.solve_tau(par, tab, g, lt, fx.lnT, fx.Bx, fx.By, fx.Bz, lnP, z0, dx, dy; logtau_cut = mass ? -1.5 : -4.0,
                         mass = mass, balance_model = bm, height_reference = hr, stop = :gn, max_steps = 80, gn_tol = 1e-4,
                         on_step = (s, u, z, i) -> push!(Φs, i.phi), prm...)
        (u = r[1], Φ0 = r[3], Φ = r[4], steps = r[5], info = r[7], Φs = Φs)
    end

    @testset "structured cube: converges ($name, $(mass ? "mass" : "τ") axis, precond $pc)" for (name, bm, prm) in models,
            (mass, pc) in ((false, :fourier), (true, :fourier), (false, :block))
        f = solve(:full; mass = mass, precond = pc); r = solve(bm; mass = mass, precond = pc, prm...)
        @info "structured cube" name mass pc full = (f.Φ0, f.Φ, f.steps, f.info.work.cg) model = (r.Φ0, r.Φ, r.steps, r.info.work.cg, r.info.reason, r.info.gn_decrement)
        @test r.info.reason == :converged && r.info.gn_decrement < 1e-4
        @test all(diff(vcat(r.Φ0, r.Φs)) .< 0)
        @test r.Φ < 0.2 * r.Φ0
        @test all(haskey(r.info.weights, k) for k in (:sf, :bfx, :bfy, :bfz, :beta))
    end

    @testset "weights with the field data: the same objective" begin
        lnP, z0, _ = PT.column_hse_tau(par, fx.lt, fx.lnT, fx.Bx, fx.By, fx.Bz, tab, g)
        args(u) = (par, tab, g, fx.lt, fx.lnT, fx.Bx, fx.By, fx.Bz, copy(u), copy(z0), dx, dy)
        kw = (balance_model = :anisotropic, aniso_beta_star = βm, aniso_eps = 0.3)
        r1 = PT.solve_tau(args(lnP)...; kw..., max_steps = 2)
        r2 = PT.solve_tau(par, tab, g, fx.lt, fx.lnT, fx.Bx, fx.By, fx.Bz, copy(r1[1]), copy(r1[2]), dx, dy; kw...,
                          max_steps = 0, weights = r1[7].weights)
        r3 = PT.solve_tau(args(lnP)...; kw..., max_steps = 0, weights = r1[7].weights)
        @test r3[3] == r1[3]                                  # the start: the same Φ from the given data
        @test r2[3] ≈ r1[4] rtol = 1e-12                      # the solution of r1 under r1's objective
        w = r1[7].weights
        @test_throws ErrorException PT.solve_tau(args(lnP)...; kw..., max_steps = 0, weights = Base.structdiff(w, NamedTuple{(:beta,)}))
        @test_throws ErrorException PT.solve_tau(args(lnP)...; balance_model = :suppressed, max_steps = 0,
                                                 weights = Base.structdiff(w, NamedTuple{(:bfx, :bfy, :bfz, :beta)}))
        @test PT.solve_tau(args(lnP)...; balance_model = :full, max_steps = 0, weights = w)[3] > 0   # :full ignores b, β
    end

    @testset "options" begin
        lt = fx.lt
        for bm in (:suppressed, :anisotropic)
            o(; kw...) = H.PoissonTauOptions(; balance_model = bm, kw...)
            @test isempty(H.option_errors(o(), lt))
            @test isempty(H.option_errors(H.PoissonMassOptions(logm_cut = -1.5, balance_model = bm), lm0))
            @test isempty(H.option_errors(o(precond = :block, damping = :marquardt), lt))
            for (oo, kw, msg) in ((o(polish = 3), (;), "polish"), (o(horiz_weight = 2.0), (;), "horiz_weight"),
                                  (o(), (slanted = true,), "inclined geometry"))
                @test any(occursin(msg, e) for e in H.option_errors(oo, lt, 0.6; kw...))
            end
        end
        @test any(occursin("suppress_beta_star", e) for e in H.option_errors(H.PoissonTauOptions(suppress_beta_star = 0.0), lt))
        @test_throws H.InvalidInput PT.solve_tau(par, tab, g, lt, fx.lnT, fx.Bx, fx.By, fx.Bz,
                                                 PT.column_hse_tau(par, lt, fx.lnT, fx.Bx, fx.By, fx.Bz, tab, g)[1:2]..., dx, dy;
                                                 balance_model = :suppressed, slant = (0.3, 0.1))
        base = "[run]\nmode=\"mhs-poisson-ltau\"\noutput=\"a\"\n[input]\nfile=\"f\"\n[poisson]\nlogtau_cut=-4.0\n"
        c0 = H.parse_config(base)
        @test c0.poisson.suppress_beta_star == 0.5
        @test H.config_hash(H.parse_config(base * "suppress_beta_star=0.5\n")) == H.config_hash(c0)
        @test H.config_hash(H.parse_config(base * "balance_model=\"suppressed\"\nsuppress_beta_star=0.3\n")) !=
              H.config_hash(H.parse_config(base * "balance_model=\"suppressed\"\n"))
        # through the embedded solver (forward only), plane-parallel μ < 1
        mk(o, v) = H.prepare_embedded(comm, :mhs_poisson_ltau; axis = lt, x = fx.x, y = fx.y, eos = tab, g = g,
                                      column = H.ColumnTauOptions(align = "ptot"), poisson = o, view = v)
        ws = mk(H.PoissonTauOptions(balance_model = :anisotropic, aniso_beta_star = βm, aniso_eps = 0.1, max_steps = 40, gn_tol = 1e-4),
                H.ViewOptions(mu = 0.6, geometry = :plane_parallel))
        r = H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; record = true)
        @test r.status.valid && r.status.reason == :converged
        @test_throws H.InvalidInput H.adjoint_embedded!(ws, H.EquilibriumCotangent(ws))
        H.free_embedded!(ws)
    end

    @testset "no allocation per operator application ($name)" for (name, bm, prm) in models
        function allocs(pr, u, c)
            v = 0.01 .* randn(MersenneTwister(3), size(pr.Rx)); o = similar(v); jx, jy, jz = similar(v), similar(v), similar(v)
            h = ntuple(_ -> similar(v), 3)
            PT.setprec!(pr)
            for _ in 1:2
                PT.Aop!(pr, o, v); PT.Minv!(pr, o, v); PT.Jbal!(pr, jx, jy, jz, v); PT.evaluate!(pr, u, c)
                PT.faces(pr) && PT.JTfull!(pr, o, jx, jy, jz, h...); PT.wgrad!(pr, o)
            end
            (A = @allocated(PT.Aop!(pr, o, v)), M = @allocated(PT.Minv!(pr, o, v)), J = @allocated(PT.Jbal!(pr, jx, jy, jz, v)),
             JT = PT.faces(pr) ? @allocated(PT.JTfull!(pr, o, jx, jy, jz, h...)) : @allocated(PT.JTop!(pr, o, jx, jy, jz)),
             E = @allocated(PT.evaluate!(pr, u, c)))
        end
        l = allocs(problem(:legacy)...); m = allocs(problem(bm; prm...)...)
        pb = problem(bm; prm...); pb[1].prec = :block; pb[1].mlm = 0.3; mb = allocs(pb...)
        slab = 8 * pb[1].n1 * ny * nx
        @info "bytes per call (legacy, model, model with column blocks)" name l m mb slab
        for k in (:A, :M, :J, :JT, :E)
            @test getproperty(m, k) - getproperty(l, k) < slab
            @test getproperty(mb, k) - getproperty(l, k) < slab
        end
    end
end

# beta_update = :consistent of the hybrid balance (balance_model = :anisotropic, aniso_eps > 0): β_f from the evaluated
# ln P (geometric face mean), its derivative in the Jacobian. The JVP of the model rows against central differences (β
# across β*: r = (β*/β)^2p from ≪ 1 to ≫ 1), the dot test, Aop! = JᵀWK′J + ereg, the gradient against differences of Φ,
# the column blocks; frozen is today's arithmetic-mean β, consistent the geometric one (equal rows and Φ with the same
# β, different Jacobians); restarts; refusals; a solve on the structured cube; allocations.

@isdefined(ETABLE) || include("embedded_helpers.jl")

@testset "balance model hybrid: beta_update = consistent" begin
    comm = MPI.COMM_WORLD
    tab = H.load_table(ETABLE)
    fx = load_tau_fixture("11x12", Colon())
    g = 274.0; nt, ny, nx = size(fx.lnT)
    par = H.slab_par(comm, nx, ny, nt)
    dx = fx.x[2] - fx.x[1]; dy = fx.y[2] - fx.y[1]
    PT = H.PoissonTau
    lm0 = fx.lt .+ 1.0
    kref(lt, mass) = argmin(abs.(lt .- (mass ? 1.5 : 0.0)))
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
        PT.face_scales!(pr); PT.face_fields!(pr, u)
        PT.evaluate!(pr, u, c)
        return pr, u, c
    end
    pβ, _, _ = problem(:anisotropic)
    βm = median(filter(isfinite, vec(pβ.beta[1:end-1, :, :])))
    hyb(ε = 0.3; kw...) = (aniso_beta_star = βm, aniso_eps = ε, kw...)
    con(ε = 0.3; kw...) = hyb(ε; beta_update = :consistent, kw...)
    face(A) = A[1:end-1, :, :]
    P⊥(b, v) = v .- (b' * v) .* b
    # linearised rows of one face: A (δr, δM) + D δb (D only with `beta`)
    function rows_lin(pr, f, j, i, dr, dm, db; beta = true)
        b = [pr.bfx[f, j, i], pr.bfy[f, j, i], pr.bfz[f, j, i]]; α = pr.mal[f, j, i]; e = pr.mee[f, j, i]
        R = [pr.Fx[f, j, i], pr.Fy[f, j, i], pr.Fz[f, j, i]]; G = R .- [pr.Mx[f, j, i], pr.My[f, j, i], pr.Mz[f, j, i]]
        t = beta ? db : 0.0
        return vcat(b' * dr, α .* P⊥(b, dr) .+ pr.mad[f, j, i] * t .* P⊥(b, R), e .* P⊥(b, dr .- dm) .+ pr.med[f, j, i] * t .* P⊥(b, G))
    end
    allrows(pr) = reduce(vcat, [PT.model_rows(pr, f, j, i) for f in 1:pr.n1-1, j in 1:ny, i in 1:nx])

    @testset "derivatives of the maps" begin
        p, βs, ε = 0.62, 0.135, 0.4
        for β in (1e-4, 0.01, 0.135, 3.0, 1e3)
            w(lb) = 1 / sqrt(1 + (βs / exp(lb))^(2p)); e(lb) = ε * sqrt(1 - w(lb)^2)
            r = (βs / β)^(2p); h = 1e-5; lb = log(β)
            @test (w(lb + h) - w(lb - h)) / 2h ≈ p * r * w(lb)^3 rtol = 1e-6
            @test (e(lb + h) - e(lb - h)) / 2h ≈ -ε * p * sqrt(r) * (1 + r)^-1.5 rtol = 1e-6
        end
    end

    @testset "start state: frozen (arithmetic mean) and consistent (geometric mean)" begin
        pf, u, c = problem(:anisotropic; hyb()...); pc, _, _ = problem(:anisotropic; con()...)
        kc, n1 = pf.kc, pf.n1
        # frozen: today's β = μ₀ (P_k + P_k+1)/(B²)‾ exactly; consistent: ln β = ln(2μ₀/(B²)‾) + (u_k + u_k+1)/2
        Δ = [u[kc+f, j, i] - u[kc+f-1, j, i] for f in 1:n1-1, j in 1:ny, i in 1:nx]
        fin = isfinite.(face(pf.beta))
        @test all(isfinite.(face(pc.beta)) .== fin)
        d = log.(face(pf.beta)[fin]) .- log.(face(pc.beta)[fin])
        @test maximum(abs, d .- log.(cosh.(Δ[fin] ./ 2))) <= 1e-12
        @info "ln β frozen − consistent at the start (= ln cosh(Δu/2))" quantiles = quantile(d, [0.5, 0.99, 1.0])
        @test pc.beta0 == pc.beta
        # the same β: identical rows and Φ
        pf.beta .= pc.beta; PT.model_maps!(pf)
        @test PT.phi(pf) == PT.phi(pc) && allrows(pf) == allrows(pc)
        # ... but different Jacobians (Aop!), the gradients by the β part
        dv = 0.01 .* randn(MersenneTwister(5), size(pf.Rx)); a = similar(dv); b = similar(dv)
        PT.Aop!(pf, a, dv); PT.Aop!(pc, b, dv)
        ja = maximum(abs, a .- b) / maximum(abs, a)
        PT.wgrad!(pf, a); PT.wgrad!(pc, b); ga = maximum(abs, a .- b) / maximum(abs, a)
        @info "consistent vs frozen at the same β: Aop! and gradient differ by" ja ga
        @test ja > 1e-4 && ga > 1e-4
    end

    cases = (("τ, cut", false, :cut, con()), ("τ, tau1", false, :tau1, con()), ("mass, cut", true, :cut, con()),
             ("τ, ε = 1, p = 2", false, :cut, con(1.0; aniso_p = 2.0)))
    @testset "Jacobian ($name)" for (name, mass, hr, prm) in cases
        pr, u, c = problem(:anisotropic; mass = mass, hr = hr, prm...)
        kc, n1 = pr.kc, pr.n1
        r = filter(isfinite, (βm ./ face(pr.beta)) .^ (2pr.mpar[2]))
        @info "r = (β*/β)^2p on the faces" name quantiles = quantile(r, [0.0, 0.01, 0.5, 0.99, 1.0])
        @test minimum(r) < 0.05 && maximum(r) > 1e2
        pr.mpar[2] == 2 && @test minimum(r) < 1e-4 && maximum(r) > 1e4
        F(u, c) = (PT.evaluate!(pr, u, c); allrows(pr))
        for seed in (7, 8)
            rng = MersenneTwister(seed)
            dv = 0.01 .* randn(rng, size(pr.Rx)); dv[1, :, :] .= 100.0 .* randn(rng, ny, nx)
            F(u, c)
            J = ntuple(_ -> similar(dv), 7)
            PT.Jfull!(pr, J[1], J[2], J[3], dv); PT.Jm!(pr, J[4], J[5], J[6]); PT.Jb!(pr, J[7])
            jrow(beta) = reduce(vcat, [rows_lin(pr, f, j, i, [J[1][f, j, i], J[2][f, j, i], J[3][f, j, i]],
                                                [J[4][f, j, i], J[5][f, j, i], J[6][f, j, i]], J[7][f, j, i]; beta = beta)
                                       for f in 1:n1-1, j in 1:ny, i in 1:nx])
            Jr = jrow(true); J0 = jrow(false)
            ε = 1e-4
            shift(s) = (v = copy(u); @views v[kc+1:nt, :, :] .+= s .* dv[2:end, :, :]; (v, c .+ s .* dv[1, :, :]))
            fd = (F(shift(ε)...) .- F(shift(-ε)...)) ./ 2ε; F(u, c)
            rel = norm(fd .- Jr) / norm(Jr); rel0 = norm(fd .- J0) / norm(Jr)
            @test rel < 1e-5
            @test rel0 > 100 * rel                         # the β terms matter
            # δ ln β against the differences of ln β
            lb(s) = (PT.evaluate!(pr, shift(s)...); log.(face(pr.beta)))
            fb = filter(isfinite, (lb(ε) .- lb(-ε)) ./ 2ε .- face(J[7])); PT.evaluate!(pr, u, c)
            @test maximum(abs, fb) <= 1e-8 * maximum(abs, J[7])
            # dot test of (δr̃, δM̃, δ ln β) through JTfull!
            W = ntuple(_ -> randn(rng, size(dv)), 7); foreach(w -> w[n1, :, :] .= 0, W)
            out = similar(dv); PT.JTfull!(pr, out, W...)
            lhs = sum(sum(J[a] .* W[a]) for a in 1:7); rhs = sum(dv .* out)
            dot = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
            @test dot <= 1e-10
            # Aop! = Jᵀ wf K′ J + ereg; wnorm2 = |W^½ J δ|² of the rows
            Av = similar(dv); PT.Aop!(pr, Av, dv)
            K = map(copy, J); PT.model_weightb!(pr, K...)
            ref = similar(dv); PT.JTfull!(pr, ref, K...); ref .+= pr.ereg .* dv
            arel = maximum(abs, Av .- ref) / maximum(abs, ref)
            @test arel <= 1e-12
            jx, jy, jz = similar(dv), similar(dv), similar(dv); PT.Jbal!(pr, jx, jy, jz, dv)
            wr = repeat(pr.wf, inner = 7)                   # rows face-major (f, j, i): 7 per face
            wn = sum(reshape(Jr .^ 2, 7 * (n1 - 1), :) .* wr)
            @test PT.wnorm2(pr, jx, jy, jz) ≈ wn rtol = 1e-10
            @test sum(dv .* Av) ≈ wn + sum(pr.ereg .* dv .^ 2) rtol = 1e-10
            # the gradient Jᵀ wf K′ (r̃, M̃, 0) of Φ/2 against central differences of Φ
            gr = similar(dv); PT.wgrad!(pr, gr)
            Φp = PT.evaluate!(pr, shift(1e-5)...)[1]; Φm = PT.evaluate!(pr, shift(-1e-5)...)[1]; PT.evaluate!(pr, u, c)
            grel = abs((Φp - Φm) / 2e-5 - 2 * sum(gr .* dv)) / abs(2 * sum(gr .* dv))
            @test grel < 1e-6
            seed == 7 && @info "consistent β Jacobian" name rel rel0 dot arel grel
        end
    end

    @testset "column blocks: exact diagonal blocks ($name)" for (name, mass, hr, prm) in cases
        pr, u, c = problem(:anisotropic; mass = mass, hr = hr, prm...)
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
        @info "consistent β column blocks" name block_rel = eb
        @test eb <= 1e-10
    end

    solve(; mass = false, prm...) = begin
        lt = mass ? lm0 : fx.lt
        lnP, z0, _ = PT.column_hse_tau(par, lt, fx.lnT, fx.Bx, fx.By, fx.Bz, tab, g; mass = mass)
        Φs = Float64[]; lg = String[]
        r = PT.solve_tau(par, tab, g, lt, fx.lnT, fx.Bx, fx.By, fx.Bz, copy(lnP), z0, dx, dy; logtau_cut = mass ? -1.5 : -4.0,
                         mass = mass, balance_model = :anisotropic, stop = :gn, max_steps = 80, gn_tol = 1e-4,
                         on_step = (s, u, z, i) -> push!(Φs, i.phi), logf = s -> push!(lg, s), prm...)
        (u = r[1], z = r[2], Φ0 = r[3], Φ = r[4], steps = r[5], info = r[7], Φs = Φs, log = lg, lnP = lnP)
    end

    @testset "structured cube: converges ($(mass ? "mass" : "τ") axis, precond $pc)" for (mass, pc) in ((false, :fourier), (true, :fourier), (false, :block))
        f = solve(; mass = mass, precond = pc, hyb()...); r = solve(; mass = mass, precond = pc, con()...)
        w = r.info.weights; fin = isfinite.(face(w.beta))
        d = log.(face(w.beta_end)[fin] ./ face(w.beta)[fin])
        @info "structured cube, consistent β" mass pc frozen = (f.Φ0, f.Φ, f.steps, f.info.work.cg, f.info.reason) consistent = (r.Φ0, r.Φ, r.steps, r.info.work.cg, r.info.reason, r.info.gn_decrement) lnβ_change = quantile(d, [0.01, 0.5, 0.99]) beta_check = r.info.beta_check
        @test r.info.reason == :converged && r.info.gn_decrement < 1e-4
        @test all(diff(vcat(r.Φ0, r.Φs)) .< 0)
        @test r.Φ < 0.2 * r.Φ0
        @test w.beta_update == :consistent && f.info.beta_check === nothing && !haskey(f.info.weights, :beta_update)
        @test r.info.beta_check.phi_end_beta ≈ r.Φ rtol = 1e-12
        # ln β/β₀ is the change of the geometric face mean of ln P
        kc = r.info.weights.kc; n1 = r.info.weights.n1
        du = [(r.u[kc+f, j, i] + r.u[kc+f-1, j, i] - r.lnP[kc+f, j, i] - r.lnP[kc+f-1, j, i]) / 2 for f in 1:n1-1, j in 1:ny, i in 1:nx]
        @test maximum(abs, d .- du[fin]) <= 1e-10
        @test count(s -> occursin("ln β/β₀ p1/p50/p99", s), r.log) == r.steps + 1
        @test any(s -> occursin("β weights at the returned state", s), r.log)
    end

    @testset "weights: restarts" begin
        lnP, z0, _ = PT.column_hse_tau(par, fx.lt, fx.lnT, fx.Bx, fx.By, fx.Bz, tab, g)
        args(u, z) = (par, tab, g, fx.lt, fx.lnT, fx.Bx, fx.By, fx.Bz, copy(u), copy(z), dx, dy)
        kw = (balance_model = :anisotropic, con()...)
        r1 = PT.solve_tau(args(lnP, z0)...; kw..., max_steps = 2)
        w = r1[7].weights
        r2 = PT.solve_tau(args(r1[1], r1[2])...; kw..., max_steps = 0, weights = w)
        r3 = PT.solve_tau(args(lnP, z0)...; kw..., max_steps = 0, weights = w)
        @test r3[3] == r1[3]                                  # the start: the same Φ (β from ln P, b and s from the weights)
        @test r2[3] ≈ r1[4] rtol = 1e-12                      # the solution of r1 under r1's objective
        @test r2[7].weights.beta ≈ w.beta_end rtol = 1e-14    # β₀ of the restart is β at r1's end
        @test_throws ErrorException PT.solve_tau(args(lnP, z0)...; balance_model = :anisotropic, hyb()..., max_steps = 0, weights = w)
        wf = PT.solve_tau(args(lnP, z0)...; balance_model = :anisotropic, hyb()..., max_steps = 0)[7].weights
        @test_throws ErrorException PT.solve_tau(args(lnP, z0)...; kw..., max_steps = 0, weights = wf)
    end

    @testset "refusals and options" begin
        lt = fx.lt
        lnP, z0, _ = PT.column_hse_tau(par, lt, fx.lnT, fx.Bx, fx.By, fx.Bz, tab, g)
        msg = "beta_update = consistent is implemented for the hybrid model only (balance_model = anisotropic, aniso_eps > 0)"
        for kw in ((balance_model = :suppressed,), (balance_model = :anisotropic, aniso_eps = 0.0), (balance_model = :full,),
                   (balance_model = :legacy,))
            @test_throws H.InvalidInput PT.solve_tau(par, tab, g, lt, fx.lnT, fx.Bx, fx.By, fx.Bz, copy(lnP), copy(z0), dx, dy;
                                                     kw..., beta_update = :consistent)
            @test_throws H.InvalidInput PT.tp_setup(par, tab, g, lt, fx.lnT, fx.Bx, fx.By, fx.Bz, z0, dx, dy; kw..., beta_update = :consistent)
            @test msg in H.option_errors(H.PoissonTauOptions(; kw..., beta_update = :consistent), lt)
        end
        @test_throws H.InvalidInput PT.tp_setup(par, tab, g, lt, fx.lnT, fx.Bx, fx.By, fx.Bz, z0, dx, dy; beta_update = :other)
        @test isempty(H.option_errors(H.PoissonTauOptions(balance_model = :anisotropic, aniso_eps = 0.1, beta_update = :consistent), lt))
        @test isempty(H.option_errors(H.PoissonMassOptions(logm_cut = -1.5, balance_model = :anisotropic, aniso_eps = 0.1,
                                                           beta_update = :consistent), lm0))
        @test any(occursin("beta_update must be", e) for e in H.option_errors(H.PoissonTauOptions(beta_update = :other), lt))
        base = "[run]\nmode=\"mhs-poisson-ltau\"\noutput=\"a\"\n[input]\nfile=\"f\"\n[poisson]\nlogtau_cut=-4.0\n"
        c0 = H.parse_config(base)
        @test c0.poisson.beta_update == "frozen"
        @test H.config_hash(H.parse_config(base * "beta_update=\"frozen\"\n")) == H.config_hash(c0)
        hy = "balance_model=\"anisotropic\"\naniso_eps=0.1\n"
        @test H.config_hash(H.parse_config(base * hy * "beta_update=\"consistent\"\n")) != H.config_hash(H.parse_config(base * hy))
        # through the embedded solver (forward only), plane-parallel μ < 1
        ws = H.prepare_embedded(comm, :mhs_poisson_ltau; axis = lt, x = fx.x, y = fx.y, eos = tab, g = g,
                                column = H.ColumnTauOptions(align = "ptot"),
                                poisson = H.PoissonTauOptions(balance_model = :anisotropic, aniso_beta_star = βm, aniso_eps = 0.1,
                                                              beta_update = :consistent, max_steps = 40, gn_tol = 1e-4),
                                view = H.ViewOptions(mu = 0.6, geometry = :plane_parallel))
        r = H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; record = true)
        @test r.status.valid && r.status.reason == :converged
        H.free_embedded!(ws)
    end

    @testset "no allocation per operator application" begin
        function allocs(pr, u, c)
            v = 0.01 .* randn(MersenneTwister(3), size(pr.Rx)); o = similar(v); jx, jy, jz = similar(v), similar(v), similar(v)
            h = ntuple(_ -> similar(v), 4)
            PT.setprec!(pr)
            for _ in 1:2
                PT.Aop!(pr, o, v); PT.Minv!(pr, o, v); PT.Jbal!(pr, jx, jy, jz, v); PT.evaluate!(pr, u, c)
                PT.faces(pr) && PT.JTfull!(pr, o, jx, jy, jz, h...); PT.wgrad!(pr, o)
            end
            (A = @allocated(PT.Aop!(pr, o, v)), M = @allocated(PT.Minv!(pr, o, v)), J = @allocated(PT.Jbal!(pr, jx, jy, jz, v)),
             JT = PT.faces(pr) ? @allocated(PT.JTfull!(pr, o, jx, jy, jz, h...)) : @allocated(PT.JTop!(pr, o, jx, jy, jz)),
             E = @allocated(PT.evaluate!(pr, u, c)), G = @allocated(PT.wgrad!(pr, o)))
        end
        l = allocs(problem(:legacy)...); m = allocs(problem(:anisotropic; con()...)...)
        pb = problem(:anisotropic; con()...); pb[1].prec = :block; pb[1].mlm = 0.3; mb = allocs(pb...)
        slab = 8 * pb[1].n1 * ny * nx
        @info "bytes per call (legacy, consistent, consistent with column blocks)" l m mb slab
        for k in (:A, :M, :J, :JT, :E)
            @test getproperty(m, k) - getproperty(l, k) < slab
            @test getproperty(mb, k) - getproperty(l, k) < slab
        end
    end
end

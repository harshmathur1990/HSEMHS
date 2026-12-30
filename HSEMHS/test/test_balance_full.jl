# balance_model = :full of mhs-poisson-ltau, -logm: the 3-vector balance on the faces, r̃_f = s_f (R̄x, R̄y, Rz/Δz_f) with
# s_f = Δz_f of the start, Φ = Σ_f wf |r̃_f|². The JVP against central differences, the dot test and Aop! = JᵀWJ + ereg;
# r̃_z = Rz at the start (the vertical part of Φ is legacy's); on a horizontally uniform cube without field the Fourier
# preconditioner is exact and legacy and full solves reach the same ln P; a structured cube with field converges; the
# limits of the first version are refused.

@isdefined(ETABLE) || include("embedded_helpers.jl")

@testset "balance model full" begin
    comm = MPI.COMM_WORLD
    tab = H.load_table(ETABLE)
    fx = load_tau_fixture("11x12", Colon())
    g = 274.0; nt, ny, nx = size(fx.lnT)
    par = H.slab_par(comm, nx, ny, nt)
    dx = fx.x[2] - fx.x[1]; dy = fx.y[2] - fx.y[1]
    PT = H.PoissonTau
    lm0 = fx.lt .+ 1.0                                        # the mass axis of test_logm
    kref(lt, mass) = argmin(abs.(lt .- (mass ? 1.5 : 0.0)))
    # (pr, u, c) of balance model `bm` at a state off the column HSE, weights and face scales formed there (the start)
    function problem(bm; mass = false, hr = :cut, μ = 1.0, lT = fx.lnT, B = (fx.Bx, fx.By, fx.Bz), noise = 0.02)
        lt = mass ? lm0 : fx.lt
        lnP, z0, _ = PT.column_hse_tau(par, lt, lT, B..., tab, g; mu = μ, mass = mass)
        pr, c = PT.tp_setup(par, tab, g, lt, lT, B..., z0, dx, dy; logtau_cut = mass ? -1.5 : -4.0, mu = μ, mass = mass,
                            balance_model = bm)
        u = copy(lnP)
        @views u[pr.kc+1:end, :, :] .+= noise .* randn(MersenneTwister(11), nt - pr.kc, ny, nx)
        PT.evaluate!(pr, u, c)
        hr == :tau1 && (pr.kref = kref(lt, mass); c = pr.z[pr.kref, :, :])
        PT.evaluate!(pr, u, c); PT.tp_weights!(pr, g, dx)
        bm == :full && PT.face_scales!(pr)
        PT.evaluate!(pr, u, c)
        return pr, u, c
    end

    @testset "Jacobian ($(mass ? "mass" : "τ") axis, height_reference $hr, μ $μ)" for (mass, hr, μ) in
            ((false, :cut, 1.0), (false, :tau1, 1.0), (true, :cut, 1.0), (true, :tau1, 1.0), (false, :cut, 0.6))
        pr, u, c = problem(:full; mass = mass, hr = hr, μ = μ)
        kc, n1 = pr.kc, pr.n1
        F(u, c) = (PT.evaluate!(pr, u, c); (copy(pr.Fx), copy(pr.Fy), copy(pr.Fz)))
        for seed in (7, 8, 9)
            rng = MersenneTwister(seed)
            dv = 0.01 .* randn(rng, size(pr.Rx)); dv[1, :, :] .= 100.0 .* randn(rng, ny, nx)
            F(u, c)
            jx = similar(dv); jy = similar(dv); jz = similar(dv)
            PT.Jfull!(pr, jx, jy, jz, dv)
            @test all(iszero, jx[n1, :, :]) && all(iszero, jz[n1, :, :])
            ε = 1e-4
            shift(s) = (v = copy(u); @views v[kc+1:nt, :, :] .+= s .* dv[2:end, :, :]; (v, c .+ s .* dv[1, :, :]))
            Fp = F(shift(ε)...); Fm = F(shift(-ε)...); F(u, c)
            fd = ((Fp[1] .- Fm[1]) ./ 2ε, (Fp[2] .- Fm[2]) ./ 2ε, (Fp[3] .- Fm[3]) ./ 2ε)
            rel = sqrt(sum(abs2, fd[1] .- jx) + sum(abs2, fd[2] .- jy) + sum(abs2, fd[3] .- jz)) /
                  sqrt(sum(abs2, jx) + sum(abs2, jy) + sum(abs2, jz))
            relz = sqrt(sum(abs2, fd[3] .- jz) / sum(abs2, jz))
            @test rel < 1e-5 && relz < 1e-5
            wx, wy, wz = randn(rng, size(dv)), randn(rng, size(dv)), randn(rng, size(dv))
            wx[n1, :, :] .= 0; wy[n1, :, :] .= 0; wz[n1, :, :] .= 0
            out = similar(dv); PT.JTfull!(pr, out, wx, wy, wz)
            lhs = sum(jx .* wx) + sum(jy .* wy) + sum(jz .* wz); rhs = sum(dv .* out)
            dot = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
            @test dot <= 1e-10
            # Aop! = Jᵀ W J + ereg
            Av = similar(dv); PT.Aop!(pr, Av, dv)
            w = vcat(pr.wf, 0.0)
            ref = similar(dv); PT.JTfull!(pr, ref, jx .* w, jy .* w, jz .* w); ref .+= pr.ereg .* dv
            arel = maximum(abs, Av .- ref) / maximum(abs, ref)
            @test arel <= 1e-12
            q = sum(dv .* Av); qq = PT.wnorm2(pr, jx, jy, jz) + sum(pr.ereg .* dv .^ 2)
            @test q ≈ qq rtol = 1e-10
            seed == 7 && @info "full Jacobian" mass hr μ rel relz dot arel
        end
    end

    @testset "start: r̃_z = Rz, the vertical part of Φ is legacy's ($(mass ? "mass" : "τ") axis)" for mass in (false, true)
        pf, u, c = problem(:full; mass = mass); pl, _, _ = problem(:legacy; mass = mass)
        n1 = pf.n1
        @test pf.Fz[1:n1-1, :, :] == pf.Rz[1:n1-1, :, :]
        @test pf.Rz == pl.Rz && pf.Rx == pl.Rx && pf.wf == pl.wf
        hf, vf, _ = PT.phi_parts(pf); hl, vl, _ = PT.phi_parts(pl)
        @test vf ≈ vl rtol = 1e-13
        @test PT.phi(pf) ≈ hf + vf rtol = 1e-13
        @info "start split of Φ (horizontal, vertical)" mass full = (hf, vf) legacy = (hl, vl) ratio_h = hf / hl
    end

    # horizontally uniform T and no field: horizontal residuals vanish, and the vertical rows of the two models differ
    # by the per-face factor s_f/Δz_f only, so both minimise to Rz = 0 (n1 − 1 rows for the n1 − 1 ln P of a column)
    lTu = repeat(fx.lnT[:, 1, 1], 1, ny, nx); B0 = zeros(size(lTu))

    @testset "uniform cube: the Fourier preconditioner is exact (height_reference $hr)" for hr in (:cut, :tau1)
        pr, u, c = problem(:full; hr = hr, lT = lTu, B = (B0, B0, B0), noise = 0.0)
        @views u[pr.kc+1:end, :, :] .+= 0.02 .* reshape(sin.(1:nt-pr.kc), :, 1, 1)
        PT.evaluate!(pr, u, c); PT.tp_weights!(pr, g, dx); PT.face_scales!(pr); PT.evaluate!(pr, u, c)
        @test maximum(abs, pr.Fx) == 0 && maximum(abs, pr.Fy) == 0
        PT.setprec!(pr)
        n1 = pr.n1; rng = MersenneTwister(5); r = randn(rng, n1); q = randn(rng, n1)
        v = [r[m] * cos(2π * (i - 1) / nx) + q[m] * sin(4π * (j - 1) / ny) for m in 1:n1, j in 1:ny, i in 1:nx]
        Av = similar(v); PT.Aop!(pr, Av, v)
        x = similar(v); PT.Minv!(pr, x, Av)
        Ax = similar(v); PT.Aop!(pr, Ax, x)
        # M⁻¹ = A⁻¹ on these modes: exact in the residual; x itself only to the conditioning, since the face average
        # does not see a vertical zig-zag of the horizontal rows (smallest modal λ ~1e-5 here, legacy's ~2e5)
        @test maximum(abs, Ax .- Av) <= 1e-12 * maximum(abs, Av)
        @test maximum(abs, x .- v) <= 1e-6 * maximum(abs, v)
    end

    solve(bm; lT = fx.lnT, B = (fx.Bx, fx.By, fx.Bz), mass = false, hr = :cut, kw...) = begin
        lt = mass ? lm0 : fx.lt
        lnP, z0, _ = PT.column_hse_tau(par, lt, lT, B..., tab, g; mass = mass)
        Φs = Float64[]; cg = Int[]
        r = PT.solve_tau(par, tab, g, lt, lT, B..., lnP, z0, dx, dy; logtau_cut = mass ? -1.5 : -4.0, mass = mass,
                         balance_model = bm, height_reference = hr, stop = :gn, max_steps = 80,
                         on_step = (s, u, z, i) -> (push!(Φs, i.phi); push!(cg, i.cg_step)), kw...)
        (u = r[1], z = r[2], Φ0 = r[3], Φ = r[4], steps = r[5], info = r[7], Φs = Φs, cg = cg)
    end

    @testset "uniform cube: legacy and full reach the same ln P" begin
        a = solve(:legacy; lT = lTu, B = (B0, B0, B0), gn_tol = 1e-10)
        b = solve(:full; lT = lTu, B = (B0, B0, B0), gn_tol = 1e-10)
        @info "uniform cube" legacy = (a.Φ0, a.Φ, a.steps, a.info.reason, sum(a.cg)) full = (b.Φ0, b.Φ, b.steps, b.info.reason, sum(b.cg)) maximum(abs, a.u .- b.u) maximum(abs, a.z .- b.z)
        @test a.Φ0 == b.Φ0                                    # the start: r̃_z = Rz and no horizontal residual
        @test a.info.reason == :converged && b.info.reason == :converged
        @test maximum(abs, a.u .- b.u) < 1e-8
        @test maximum(abs, a.z .- b.z) < 1e-3                 # [m]
    end

    @testset "structured cube with field: converges ($(mass ? "mass" : "τ") axis, height_reference $hr)" for (mass, hr) in
            ((false, :cut), (false, :tau1), (true, :cut))
        a = solve(:legacy; mass = mass, hr = hr, gn_tol = 1e-4); b = solve(:full; mass = mass, hr = hr, gn_tol = 1e-4)
        @info "structured cube: legacy vs full" mass hr legacy = (Φ0 = a.Φ0, Φ = a.Φ, steps = a.steps, reason = a.info.reason, cg = a.info.work.cg, gn = a.info.gn_decrement) full = (Φ0 = b.Φ0, Φ = b.Φ, steps = b.steps, reason = b.info.reason, cg = b.info.work.cg, gn = b.info.gn_decrement) cg_per_step_legacy = a.cg cg_per_step_full = b.cg
        @test b.info.reason == :converged
        @test b.info.gn_decrement < 1e-4
        @test all(diff(vcat(b.Φ0, b.Φs)) .< 0)                # Φ decreases on every accepted step
        @test b.Φ < 0.1 * b.Φ0
        @test b.info.work.cg <= 3 * a.info.work.cg + 50       # the face preconditioner works about as well as legacy's
        @test haskey(b.info.weights, :sf) && !haskey(a.info.weights, :sf)
    end

    @testset "weights with the face scales: the same objective" begin
        lnP, z0, _ = PT.column_hse_tau(par, fx.lt, fx.lnT, fx.Bx, fx.By, fx.Bz, tab, g)
        args(u) = (par, tab, g, fx.lt, fx.lnT, fx.Bx, fx.By, fx.Bz, copy(u), copy(z0), dx, dy)
        r1 = PT.solve_tau(args(lnP)...; balance_model = :full, max_steps = 2)
        r2 = PT.solve_tau(args(lnP)...; balance_model = :full, max_steps = 2, weights = r1[7].weights)
        @test r2[3] == r1[3]
        w = r1[7].weights; sf2 = copy(w.sf); sf2[1:end-1, :, :] .*= 2
        r3 = PT.solve_tau(args(lnP)...; balance_model = :full, max_steps = 0, weights = merge(w, (sf = sf2,)))
        @test r3[3] ≈ 4 * r1[3] rtol = 1e-12                  # Φ scales with s_f²: the face scales are part of Φ
        @test_throws ErrorException PT.solve_tau(args(lnP)...; balance_model = :full, max_steps = 1,
                                                 weights = Base.structdiff(w, NamedTuple{(:sf,)}))
        @test_throws ErrorException PT.solve_tau(args(lnP)...; max_steps = 1, weights = w)
    end

    @testset "refusals of the first version" begin
        lt = fx.lt
        full(; kw...) = H.PoissonTauOptions(; balance_model = :full, kw...)
        @test isempty(H.option_errors(full(), lt))
        @test isempty(H.option_errors(H.PoissonMassOptions(logm_cut = -1.5, balance_model = :full), lm0))
        for (o, kw, msg) in ((full(precond = :block), (;), "precond = :fourier"), (full(precond = :switch), (;), "precond = :fourier"),
                             (full(polish = 3), (;), "polish"), (full(horiz_weight = 2.0), (;), "horiz_weight"),
                             (full(), (slanted = true,), "inclined geometry"),
                             (H.PoissonTauOptions(balance_model = :suppressed), (;), "not implemented yet"),
                             (H.PoissonTauOptions(balance_model = :anisotropic), (;), "not implemented yet"))
            @test any(occursin(msg, e) for e in H.option_errors(o, lt, 0.6; kw...))
        end
        mk(o, v) = H.prepare_embedded(comm, :mhs_poisson_ltau; axis = lt, x = fx.x, y = fx.y, eos = tab, g = g,
                                      column = H.ColumnTauOptions(align = "ptot"), poisson = o, view = v)
        @test_throws H.InvalidInput mk(full(), H.ViewOptions(mu = 0.6, azimuth_deg = 30.0, geometry = :inclined))
        @test_throws H.InvalidInput mk(full(precond = :hybrid), H.ViewOptions())
        @test_throws H.InvalidInput mk(full(polish = 3), H.ViewOptions())
        @test_throws H.InvalidInput mk(H.PoissonTauOptions(balance_model = :anisotropic), H.ViewOptions())
        lnP, z0, _ = PT.column_hse_tau(par, lt, fx.lnT, fx.Bx, fx.By, fx.Bz, tab, g)
        @test_throws H.InvalidInput PT.solve_tau(par, tab, g, lt, fx.lnT, fx.Bx, fx.By, fx.Bz, copy(lnP), copy(z0), dx, dy;
                                                 balance_model = :full, slant = (0.3, 0.1))
        # plane-parallel μ < 1 is the vertical-column code: accepted; forward only (no adjoint, no tangent)
        ws = mk(full(max_steps = 40, gn_tol = 1e-4), H.ViewOptions(mu = 0.6, geometry = :plane_parallel))
        r = H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; record = true)
        @test r.status.valid && r.status.reason == :converged
        @test_throws H.InvalidInput H.adjoint_embedded!(ws, H.EquilibriumCotangent(ws))
        @test_throws H.InvalidInput H.tangent_embedded!(ws, zeros(size(fx.lnT)))
        H.free_embedded!(ws)
        base = "[run]\nmode=\"mhs-poisson-ltau\"\noutput=\"a\"\n[input]\nfile=\"f\"\n[poisson]\nlogtau_cut=-4.0\n"
        cf = H.parse_config(base * "balance_model=\"full\"\n")
        @test cf.poisson.balance_model == "full" && H.config_hash(cf) != H.config_hash(H.parse_config(base))
    end

    @testset "no allocation per operator application" begin
        function allocs(pr, u, c)
            v = 0.01 .* randn(MersenneTwister(3), size(pr.Rx)); o = similar(v); jx, jy, jz = similar(v), similar(v), similar(v)
            PT.setprec!(pr)
            for _ in 1:2
                PT.Aop!(pr, o, v); PT.Minv!(pr, o, v); PT.Jbal!(pr, jx, jy, jz, v); PT.evaluate!(pr, u, c)
                PT.full(pr) && PT.JTfull!(pr, o, jx, jy, jz)
            end
            (A = @allocated(PT.Aop!(pr, o, v)), M = @allocated(PT.Minv!(pr, o, v)), J = @allocated(PT.Jbal!(pr, jx, jy, jz, v)),
             JT = PT.full(pr) ? @allocated(PT.JTfull!(pr, o, jx, jy, jz)) : @allocated(PT.JTop!(pr, o, jx, jy, jz)),
             E = @allocated(PT.evaluate!(pr, u, c)))
        end
        pl = problem(:legacy); l = allocs(pl...); f = allocs(problem(:full)...)
        slab = 8 * pl[1].n1 * ny * nx                         # bytes of one (n1, ny, nx) array
        @info "bytes per call (legacy, full)" l f slab
        # the extra bytes are the task bookkeeping of the extra threaded loops (one or two per call), less than an array
        for k in (:A, :M, :J, :JT, :E)
            @test getproperty(f, k) - getproperty(l, k) < slab
        end
    end
end

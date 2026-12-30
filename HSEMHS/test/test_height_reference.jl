# height_reference = :tau1 of mhs-poisson-ltau, -logm: the height unknown of each column at the level nearest τ = 1 (mass
# axis: log10 m = 1.5) instead of at the cut. A relabelling of the unknowns: the same heights give the same residuals and Φ,
# the Jacobian (JVP against central differences, JᵀW against J) and the column blocks hold for the new slot 1, and a
# solve reaches the same Φ and heights. Also the configuration plumbing of the options added with it.

@isdefined(ETABLE) || include("embedded_helpers.jl")

@testset "height reference" begin
    comm = MPI.COMM_WORLD
    tab = H.load_table(ETABLE)
    fx = load_tau_fixture("11x12", Colon())
    g = 274.0; nt, ny, nx = size(fx.lnT)
    par = H.slab_par(comm, nx, ny, nt)
    dx = fx.x[2] - fx.x[1]; dy = fx.y[2] - fx.y[1]
    PT = H.PoissonTau
    lm0 = fx.lt .+ 1.0                                        # the mass axis of test_logm
    kref(lt, mass) = argmin(abs.(lt .- (mass ? 1.5 : 0.0)))
    # (pr, u, c) at kref = kc, and the same problem with the reference at kref (c = z there): one TP, two labellings
    function problem(μ, φ, bal; mass = false, prec = :fourier)
        v = H.ViewOptions(mu = μ, azimuth_deg = φ, geometry = :inclined)
        lt = mass ? lm0 : fx.lt
        lnP, z0, _ = PT.column_hse_tau(par, lt, fx.lnT, fx.Bx, fx.By, fx.Bz, tab, g; mu = μ, mass = mass)
        pr, c = PT.tp_setup(par, tab, g, lt, fx.lnT, fx.Bx, fx.By, fx.Bz, z0, dx, dy; logtau_cut = mass ? -1.5 : -4.0,
                            mu = μ, slant = H.slant(v), balance = bal, precond = prec, mass = mass)
        u = copy(lnP)                                         # a state off the column HSE below the cut
        @views u[pr.kc+1:end, :, :] .+= 0.02 .* randn(MersenneTwister(11), nt - pr.kc, ny, nx)
        return pr, u, c, kref(lt, mass)
    end

    @testset "option validation and config" begin
        lt = fx.lt
        @test isempty(H.option_errors(H.PoissonTauOptions(height_reference = :tau1), lt))
        for (o, msg) in ((H.PoissonTauOptions(balance_model = :suppressed), "not implemented yet"),
                         (H.PoissonTauOptions(balance_model = :anisotropic), "not implemented yet"),
                         (H.PoissonTauOptions(balance_model = :bogus), "balance_model must be"),
                         (H.PoissonTauOptions(aniso_beta_star = 0.0), "aniso_beta_star"),
                         (H.PoissonTauOptions(aniso_p = -1.0), "aniso_p"),
                         (H.PoissonTauOptions(aniso_eps = -0.1), "aniso_eps"),
                         (H.PoissonTauOptions(height_reference = :top), "height_reference must be"),
                         (H.PoissonTauOptions(height_reference = :tau1, polish = 3), "polish"))
            @test any(occursin(msg, e) for e in H.option_errors(o, lt))
        end
        @test isempty(H.option_errors(H.PoissonMassOptions(logm_cut = -1.5, height_reference = :tau1), lm0))
        base = "[run]\nmode=\"mhs-poisson-ltau\"\noutput=\"a\"\n[input]\nfile=\"f\"\n[poisson]\nlogtau_cut=-4.0\n"
        c0 = H.parse_config(base)
        @test c0.poisson.balance_model == "legacy" && c0.poisson.height_reference == "cut" && c0.poisson.start_file == ""
        cd = H.parse_config(base * "balance_model=\"legacy\"\naniso_beta_star=0.135\naniso_p=0.62\naniso_eps=0.0\n" *
                            "height_reference=\"cut\"\nstart_file=\"\"\n")
        @test H.config_hash(cd) == H.config_hash(c0)          # defaults leave earlier hashes unchanged
        @test H.config_hash(H.parse_config(base * "height_reference=\"tau1\"\n")) != H.config_hash(c0)
    end

    @testset "same heights, same residuals and Φ ($(mass ? "mass" : "τ") axis, μ $μ)" for (μ, φ, mass) in
            ((1.0, 0.0, false), (0.6, 45.0, false), (0.6, 45.0, true))
        pr, u, c, kr = problem(μ, φ, :vertical; mass = mass)
        @test kr > pr.kc
        Φ1, _ = PT.evaluate!(pr, u, c); PT.tp_weights!(pr, g, dx); Φ1, _ = PT.evaluate!(pr, u, c)
        z1 = copy(pr.z); R1 = (copy(pr.Rx), copy(pr.Ry), copy(pr.Rz))
        pr.kref = kr; cr = z1[kr, :, :]
        Φ2, _ = PT.evaluate!(pr, u, cr)
        @test maximum(abs, pr.z .- z1) <= 1e-12 * maximum(abs, z1)
        @test Φ2 ≈ Φ1 rtol = 1e-12
        for (a, b) in zip(R1, (pr.Rx, pr.Ry, pr.Rz))
            @test norm(a .- b) <= 1e-12 * norm(a)
        end
        pr.kref = pr.kc                                       # back: kref = kc is the legacy labelling exactly
        PT.evaluate!(pr, u, c)
        @test pr.z == z1
    end

    @testset "Jacobian with the reference at τ = 1 ($(mass ? "mass" : "τ") axis, μ $μ, φ $φ, $bal balance)" for (μ, φ, bal, mass) in
            ((1.0, 0.0, :vertical, false), (0.6, 45.0, :vertical, false), (0.5, 200.0, :ray, false), (0.25, 120.0, :vertical, false),
             (1.0, 0.0, :vertical, true), (0.6, 45.0, :vertical, true))
        pr, u, c0, kr = problem(μ, φ, bal; mass = mass)
        kc, n1 = pr.kc, pr.n1
        PT.evaluate!(pr, u, c0); c = pr.z[kr, :, :]; pr.kref = kr
        R(u, c) = (PT.evaluate!(pr, u, c); (copy(pr.Rx), copy(pr.Ry), copy(pr.Rz)))
        rng = MersenneTwister(7)
        dv = 0.01 .* randn(rng, size(pr.Rx)); dv[1, :, :] .= 100.0 .* randn(rng, size(c))
        R(u, c)
        jx = similar(dv); jy = similar(dv); jz = similar(dv)
        PT.Jop!(pr, jx, jy, jz, dv)
        wx, wy, wz = randn(rng, size(dv)), randn(rng, size(dv)), randn(rng, size(dv)); wz[n1, :, :] .= 0
        out = similar(dv)
        PT.JTop!(pr, out, wx, wy, wz)
        lhs = sum(jx .* wx) + sum(jy .* wy) + sum(jz .* wz); rhs = sum(dv .* out)
        @test abs(lhs - rhs) <= 1e-10 * max(abs(lhs), abs(rhs))
        ε = 1e-4
        shift(s) = (v = copy(u); @views v[kc+1:nt, :, :] .+= s .* dv[2:end, :, :]; (v, c .+ s .* dv[1, :, :]))
        Rp = R(shift(ε)...); Rm = R(shift(-ε)...)
        fd = ((Rp[1] .- Rm[1]) ./ 2ε, (Rp[2] .- Rm[2]) ./ 2ε, (Rp[3] .- Rm[3]) ./ 2ε)
        num = sqrt(sum(abs2, fd[1] .- jx) + sum(abs2, fd[2] .- jy) + sum(abs2, fd[3][1:n1-1, :, :] .- jz[1:n1-1, :, :]))
        den = sqrt(sum(abs2, jx) + sum(abs2, jy) + sum(abs2, jz))
        @test num / den < 1e-5
        # the heights above the reference move with δc minus the δu terms, those above the cut rigidly with the cut level
        R(u, c); dz = PT.scratch(pr, 5)
        zp = (R(shift(ε)...); copy(pr.z)); zm = (R(shift(-ε)...); copy(pr.z))
        dzfd = (zp .- zm) ./ 2ε
        @test maximum(abs, dzfd[kc:nt, :, :] .- dz) <= 1e-6 * maximum(abs, dz)
        @test maximum(abs, dzfd[1:kc, :, :] .- reshape(dz[1, :, :], 1, ny, nx)) <= 1e-6 * maximum(abs, dz)
    end

    @testset "column blocks with the reference at τ = 1 (μ $μ, φ $φ, $bal balance)" for (μ, φ, bal) in
            ((1.0, 0.0, :vertical), (0.6, 45.0, :vertical), (0.6, 45.0, :ray))
        pr, u, c0, kr = problem(μ, φ, bal; prec = :block)
        @test pr.prec == :block
        PT.evaluate!(pr, u, c0); c = pr.z[kr, :, :]; pr.kref = kr
        PT.evaluate!(pr, u, c); PT.tp_weights!(pr, g, dx); PT.evaluate!(pr, u, c)
        PT.setprec!(pr)
        bal == :ray && (pr.mlm = 0.3; PT.setprec!(pr))
        n1 = pr.n1
        e = zeros(n1, ny, nx); out = similar(e)
        for (j, i) in ((1, 1), (ny, nx), (5, 6), (ny, 1))
            L = LowerTriangular(pr.blk[:, :, j, i]); B = L * L'
            A = zeros(n1, n1)
            for m in 1:n1
                fill!(e, 0.0); e[m, j, i] = 1.0
                PT.Aop!(pr, out, e); A[:, m] = out[:, j, i]
            end
            @test maximum(abs, B .- A) <= 1e-10 * maximum(abs, A)
        end
    end

    @testset "Fourier preconditioner: the δz map of the layer-median operator (kref $(hr))" for hr in (:cut, :tau1)
        # horizontally uniform T and no field: the layer medians are the values and the operator is diagonal in the
        # horizontal Fourier modes, where it equals the Fourier preconditioner (its S, the δz map, at s² ≠ 0): M⁻¹ A v = v
        lT = repeat(fx.lnT[:, 1, 1], 1, ny, nx); B0 = zeros(size(lT))
        lnP, z0, _ = PT.column_hse_tau(par, fx.lt, lT, B0, B0, B0, tab, g)
        pr, c = PT.tp_setup(par, tab, g, fx.lt, lT, B0, B0, B0, z0, dx, dy; logtau_cut = -4.0)
        u = copy(lnP); @views u[pr.kc+1:end, :, :] .+= 0.02 .* reshape(sin.(1:nt-pr.kc), :, 1, 1)
        PT.evaluate!(pr, u, c)
        if hr == :tau1
            pr.kref = kref(fx.lt, false); c = pr.z[pr.kref, :, :]
        end
        PT.evaluate!(pr, u, c); PT.tp_weights!(pr, g, dx); PT.evaluate!(pr, u, c)
        PT.setprec!(pr)
        n1 = pr.n1; rng = MersenneTwister(5); r = randn(rng, n1); q = randn(rng, n1)
        v = [r[m] * cos(2π * (i - 1) / nx) + q[m] * sin(4π * (j - 1) / ny) for m in 1:n1, j in 1:ny, i in 1:nx]
        Av = similar(v); PT.Aop!(pr, Av, v)
        x = similar(v); PT.Minv!(pr, x, Av)
        @test maximum(abs, x .- v) <= 1e-8 * maximum(abs, v)
    end

    # Φ sees the heights through centred differences, blind to a column shift in the Nyquist mode of an even dimension:
    # a null direction of Φ that the regularisation of slot 1 holds at its start value, so solves with different slot-1
    # levels end apart by such a shift (the start heights differ in it between the cut and the τ = 1 level)
    nyq(n, k) = iseven(n) ? (-1.0)^(k - 1) : 0.0
    sy = [nyq(ny, j) for j in 1:ny, i in 1:nx]; sx = [nyq(nx, i) for j in 1:ny, i in 1:nx]

    @testset "a Nyquist column shift is a null direction of Φ" begin
        pr, u, c, _ = problem(1.0, 0.0, :vertical)
        Φ1, _ = PT.evaluate!(pr, u, c); PT.tp_weights!(pr, g, dx); Φ1, _ = PT.evaluate!(pr, u, c)
        Φ2, _ = PT.evaluate!(pr, u, c .+ 300.0 .* (sy .+ sx) .+ 50.0)
        @test any(!=(0), sy .+ sx)
        @test Φ2 ≈ Φ1 rtol = 1e-10
    end

    @testset "solve: the same Φ and heights ($(mass ? "mass" : "τ") axis, precond $prec)" for (mass, prec) in
            ((false, :fourier), (false, :block), (true, :fourier))
        mode = mass ? :mhs_poisson_logm : :mhs_poisson_ltau
        mk(hr) = H.prepare_embedded(comm, mode; axis = mass ? lm0 : fx.lt, x = fx.x, y = fx.y, eos = tab, g = g,
                                    column = H.ColumnTauOptions(align = "ptot"),
                                    poisson = mass ? H.PoissonMassOptions(logm_cut = -1.5, max_steps = 60, gn_tol = 1e-7, precond = prec, height_reference = hr) :
                                              H.PoissonTauOptions(logtau_cut = -4.0, max_steps = 60, gn_tol = 1e-7, precond = prec, height_reference = hr))
        solve(ws) = (r = H.snapshot(H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz)); H.free_embedded!(ws); r)
        a = solve(mk(:cut)); b = solve(mk(:tau1))
        @test a.status.valid && b.status.valid
        @test a.status.phi0 ≈ b.status.phi0 rtol = 1e-10
        @test b.status.phi ≈ a.status.phi rtol = 1e-3
        d = a.z .- b.z; dc = d[kref(mass ? lm0 : fx.lt, mass), :, :]
        fit = mean(dc) .+ (any(!=(0), sy) ? sum(dc .* sy) / sum(abs2, sy) .* sy : 0.0) .+
              (any(!=(0), sx) ? sum(dc .* sx) / sum(abs2, sx) .* sx : 0.0)
        @info "height reference: heights apart by the null shift" maximum(abs, d) maximum(abs, d .- reshape(fit, 1, ny, nx))
        @test maximum(abs, d .- reshape(fit, 1, ny, nx)) < 5.0   # [m], apart from the null column shift
        @test maximum(abs, a.lnP .- b.lnP) < 1e-4
    end

    @testset "no adjoint or tangent with height_reference = :tau1" begin
        ws = H.prepare_embedded(comm, :mhs_poisson_ltau; axis = fx.lt, x = fx.x, y = fx.y, eos = tab, g = g,
                                column = H.ColumnTauOptions(align = "ptot"),
                                poisson = H.PoissonTauOptions(logtau_cut = -4.0, height_reference = :tau1))
        r = H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; record = true)
        @test r.status.valid
        @test_throws H.InvalidInput H.adjoint_embedded!(ws, H.EquilibriumCotangent(ws))
        @test_throws H.InvalidInput H.tangent_embedded!(ws, zeros(size(fx.lnT)))
        H.free_embedded!(ws)
    end
end

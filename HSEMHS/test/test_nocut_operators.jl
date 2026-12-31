# vertical_quadrature = :simpson4 and horizontal_derivative = :common_height (PoissonTau module header): the heights and
# vertical rows on 4 Simpson substeps against a fine reference; the Cartesian derivatives at common heights on analytic
# fields, the Lorentz force of an analytic B and a manufactured hydrostatic state on corrugated τ surfaces (new and
# τ-surface operators); the Jacobian against central differences, dot tests, Aop! = Jᵀ W J + ereg and the gradient
# (legacy and hybrid with consistent β, cut and no cut, each operator alone and both); column blocks exact; the Fourier
# preconditioner exact on one mode; :auto, refusals, config hash; a no-cut solve; checkpoint and resume; allocations.

@isdefined(ETABLE) || include("embedded_helpers.jl")

@testset "no-cut operators: Simpson heights, common-height derivatives" begin
    comm = MPI.COMM_WORLD
    tab = H.load_table(ETABLE)
    fx = load_tau_fixture("11x12", Colon())
    g = 274.0; nt, ny, nx = size(fx.lnT)
    par = H.slab_par(comm, nx, ny, nt)
    dx = fx.x[2] - fx.x[1]; dy = fx.y[2] - fx.y[1]
    PT = H.PoissonTau
    NOCUT = fx.lt[2]; k0 = argmin(abs.(fx.lt))
    NEW = (vertical_quadrature = :simpson4, horizontal_derivative = :common_height)
    hyb = (aniso_beta_star = 0.5, aniso_eps = 0.3, beta_update = :consistent)
    LN10ref = log(10.0)
    function problem(; cut = -4.0, tau1 = false, bm = :anisotropic, lT = fx.lnT, B = (fx.Bx, fx.By, fx.Bz), noise = 0.02, rel = nothing,
                     prm...)
        lnP, z0, _ = PT.column_hse_tau(par, fx.lt, lT, B..., tab, g)
        pr, c = PT.tp_setup(par, tab, g, fx.lt, lT, B..., z0, dx, dy; logtau_cut = cut, balance_model = bm, prm...)
        u = copy(lnP)
        noise isa Real ? (@views u[pr.kc+1:end, :, :] .+= noise .* randn(MersenneTwister(11), nt - pr.kc, ny, nx)) :
                         (@views u[pr.kc+1:end, :, :] .+= noise(pr.kc))
        PT.evaluate!(pr, u, c)
        tau1 && (pr.kref = max(k0, pr.kc); c = pr.z[pr.kref, :, :])
        PT.evaluate!(pr, u, c); PT.tp_weights!(pr, g, dx)
        PT.faces(pr) && PT.face_scales!(pr); PT.withM(pr) && PT.face_fields!(pr, u)
        rel === nothing || PT.reliability!(pr, PT.reliability_factors(fx.lt, pr.kc, pr.n1, rel...))
        PT.evaluate!(pr, u, c)
        return pr, u, c
    end

    @testset "Simpson heights against a fine reference (no cut)" begin
        # Δz_f of the 4-substep Simpson rule and of the trapezoid against 1024 Simpson substeps with the same linear ln T,
        # ln P in ln τ (the integrand a = μτ/χ of the table), on the fixture columns (a transition region at the top)
        ps, u, c = problem(; cut = NOCUT, tau1 = true, bm = :legacy, NEW...)
        pt, _, _ = problem(; cut = NOCUT, tau1 = true, bm = :legacy)
        PT.evaluate!(ps, u, c); PT.evaluate!(pt, u, c)
        n1, kc = ps.n1, ps.kc
        aint(k, j, i, θ) = (lp = u[k, j, i] + θ * (u[k+1, j, i] - u[k, j, i]);
                            exp(LN10ref * (fx.lt[k] + θ * (fx.lt[k+1] - fx.lt[k])) - H.state(tab, fx.lnT[k, j, i] + θ * (fx.lnT[k+1, j, i] - fx.lnT[k, j, i]), lp)[3]))
        es = Float64[]; et = Float64[]; sz = 0.0; ok = true
        for i in 1:nx, j in 1:ny, f in 1:n1-1
            k = kc + f - 1; h = LN10ref * (fx.lt[k+1] - fx.lt[k]); N = 1024
            ref = h / (3N) * sum((q == 0 || q == N ? 1 : isodd(q) ? 4 : 2) * aint(k, j, i, q / N) for q in 0:N)
            ds = ps.z[k, j, i] - ps.z[k+1, j, i]; dt = pt.z[k, j, i] - pt.z[k+1, j, i]
            push!(es, abs(ds / ref - 1)); push!(et, abs(dt / ref - 1)); ok &= ds > 0
        end
        # heights anchored at τ = 1: the error at the top level of the solved range
        @info "Δz of 4 Simpson substeps and of the trapezoid against 1024 substeps (relative)" simpson_p50_p99_max = (median(es), quantile(es, 0.99), maximum(es)) trapezoid_p50_p99_max = (median(et), quantile(et, 0.99), maximum(et))
        @test ok && all(diff(ps.z[:, 1, 1]) .< 0)
        @test quantile(es, 0.99) < 0.05 * quantile(et, 0.99) && maximum(es) < 0.1
    end

    @testset "Cartesian derivatives at common heights: analytic fields, second order" begin
        # a corrugated geometry z(k, x, y) = z̄_k + A sin(kx x) cos(ky y) w(k), f = sin(kx x + φ) cos(ky y) e^(−z/L) + z/L₂ as ln P and
        # B = 0: R_x = −D_x f against −∂f/∂x at the node; B analytic with u = 0: L against (∇ × B/μ₀) × B (interior nodes)
        function grid(N, M)
            lt = collect(range(-4.0, 2.0; length = M)); x = collect(0:N-1) .* (4e6 / N); y = copy(x)
            zb = range(1.0e6, -0.2e6; length = M); A = 9e4      # a fixed corrugation (~3 levels of the coarse grid)
            z = [zb[k] + A * sin(2π * x[i] / 4e6) * cos(2π * y[j] / 4e6) * (1 + 0.5 * sin(zb[k] / 3e5)) for k in 1:M, j in 1:N, i in 1:N]
            return lt, x, y, z
        end
        f(x, y, z) = sin(2π * x / 4e6 + 0.3) * cos(2π * y / 4e6) * exp(-z / 2e6) + z / 3e6
        fxa(x, y, z) = 2π / 4e6 * cos(2π * x / 4e6 + 0.3) * cos(2π * y / 4e6) * exp(-z / 2e6)
        Ban(x, y, z) = (1e-2 * cos(2π * y / 4e6) * exp(-z / 1e6), 2e-2 * sin(2π * x / 4e6), 1e-2 * sin(2π * x / 4e6) * cos(2π * y / 4e6))
        function Jan(x, y, z)                                  # ∇ × B / μ₀ of Ban
            k = 2π / 4e6
            dBx_dy = -1e-2 * k * sin(k * y) * exp(-z / 1e6); dBx_dz = -1e-2 / 1e6 * cos(k * y) * exp(-z / 1e6)
            dBy_dx = 2e-2 * k * cos(k * x); dBz_dx = 1e-2 * k * cos(k * x) * cos(k * y); dBz_dy = -1e-2 * k * sin(k * x) * sin(k * y)
            return ((dBz_dy - 0.0) / H.MU0, (dBx_dz - dBz_dx) / H.MU0, (dBy_dx - dBx_dy) / H.MU0)
        end
        errs = Float64[]; lerrs = Float64[]
        for (N, M) in ((16, 41), (32, 81))
            lt, x, y, z = grid(N, M)
            p1 = H.slab_par(comm, N, N, M)
            lT = fill(log(6000.0), M, N, N); Z0 = zeros(M, N, N)
            pr, _ = PT.tp_setup(p1, tab, g, lt, lT, Z0, Z0, Z0, z, x[2] - x[1], y[2] - y[1]; logtau_cut = lt[2], NEW...)
            pr.z .= z
            u = [f(x[i], y[j], z[k, j, i]) for k in 1:M, j in 1:N, i in 1:N]
            PT.common_height!(pr, u)
            e = maximum(abs(-pr.Rx[m, j, i] - fxa(x[i], y[j], z[PT.node(pr, m), j, i])) for m in 3:pr.n1-2, j in 1:N, i in 1:N)
            push!(errs, e / maximum(abs, fxa.(x, 0.0, 0.0)))
            # the Lorentz force of the analytic B (fields on the τ grid at the node heights)
            Bs = [[Ban(x[i], y[j], z[k, j, i])[c] for k in 1:M, j in 1:N, i in 1:N] for c in 1:3]
            pb, _ = PT.tp_setup(p1, tab, g, lt, lT, Bs..., z, x[2] - x[1], y[2] - y[1]; logtau_cut = lt[2], NEW...)
            pb.z .= z; PT.common_height!(pb, zeros(M, N, N))
            le = 0.0; ls = 0.0
            for i in 1:N, j in 1:N, m in 3:pb.n1-2
                k = PT.node(pb, m); B = Ban(x[i], y[j], z[k, j, i]); J = Jan(x[i], y[j], z[k, j, i])
                L = (J[2] * B[3] - J[3] * B[2], J[3] * B[1] - J[1] * B[3], J[1] * B[2] - J[2] * B[1])
                le = max(le, abs(pb.Lx[k, j, i] - L[1]), abs(pb.Ly[k, j, i] - L[2]), abs(pb.Lz[k, j, i] - L[3])); ls = max(ls, maximum(abs, L))
            end
            push!(lerrs, le / ls)
        end
        @info "D_x at common heights, max relative error (16², 41 levels; 32², 81)" errs order = log2(errs[1] / errs[2]) lorentz = lerrs lorentz_order = log2(lerrs[1] / lerrs[2])
        @test errs[2] < 1e-2 && log2(errs[1] / errs[2]) > 1.8
        @test lerrs[2] < 2e-2 && log2(lerrs[1] / lerrs[2]) > 0.9  # (∂z along the column: first order on the non-uniform mesh)
    end

    @testset "manufactured hydrostatic state on corrugated τ surfaces" begin
        # ln P = q(z) with ρ/P = 1/(g H(z)) (g ρ/P = −dq/dz), B = 0: the Cartesian horizontal balance is exact (r_x = r_y = 0).
        # Geometry: the fixture's Simpson heights of its column HSE (corrugated τ surfaces). The common-height
        # R_x against the τ-surface R_x = −∂x q|τ − W ∂x z|τ (W = −q′ exact), relative to |q′|, on nodes whose four
        # neighbours bracket their height
        Z0 = zeros(size(fx.lnT))
        pr, u0, c = problem(; cut = NOCUT, tau1 = true, bm = :legacy, B = (Z0, Z0, Z0), noise = 0.0, NEW...)
        z = copy(pr.z)
        @test all(diff(z; dims = 1) .< 0)
        zt = median(z[argmin(abs.(fx.lt .+ 6.5)), :, :])
        H1, H2, wt = 150e3, 5000e3, 200e3
        function qt(z)                                         # −∫ dz/H(z), H = H1 + (H2 − H1)(1 + tanh((z − z_t)/w))/2
            yy = (z - zt) / wt; a = log(H2); b = log(H1) - 2yy
            return -((z - zt) / H2 - wt / 2 * (1 / H1 - 1 / H2) * (max(a, b) + log1p(exp(-abs(a - b)))))
        end
        for (name, q, dq) in (("linear, H 150 km", z -> -z / 150e3, z -> -1 / 150e3),
                              ("tanh, H 150 → 5000 km", qt, z -> -1 / (H1 + (H2 - H1) * (1 + tanh((z - zt) / wt)) / 2)))
            u = q.(z); pr.z .= z
            PT.common_height!(pr, u)
            n1 = pr.n1
            un = PT.levels!(zeros(n1, ny, nx), u, pr.kc:nt); zn = PT.levels!(zeros(n1, ny, nx), z, pr.kc:nt)
            ux = H.Slab.sddx!(zeros(n1, ny, nx), un, dx, par); zx = H.Slab.sddx!(zeros(n1, ny, nx), zn, dx, par)
            new = Float64[]; old = Float64[]; lev = Float64[]
            for i in 1:nx, j in 1:ny, m in 1:n1
                all(d -> 0 < pr.chk[d][m, j, i] < nt, 1:4) || continue        # the four neighbours bracket the height
                k = PT.node(pr, m); s = abs(dq(z[k, j, i]))
                isfinite(pr.Rx[m, j, i]) || continue                          # (ln P = −z/150 km overflows e^−u at the top)
                push!(new, abs(pr.Rx[m, j, i]) / s); push!(old, abs(-ux[m, j, i] + dq(z[k, j, i]) * zx[m, j, i]) / s); push!(lev, fx.lt[k])
            end
            # (−∂x q|τ − W ∂x z|τ with W = −q′: the τ-surface residual; −q′ ∂x z = W ∂x z)
            st(v) = (median(v), quantile(v, 0.99), maximum(v)); lo = lev .>= -5.0     # the levels below log τ −5 and all
            @info "manufactured hydrostatic state ($name): |R_x|/|q′| p50/p99/max, common height vs τ surface" length(new) new = st(new) old = st(old) new_below_m5 = st(new[lo]) old_below_m5 = st(old[lo])
            if startswith(name, "linear")                      # exact for both (q linear along z, W = −q′ exact)
                @test maximum(new) < 1e-10
            else                                               # the corrugated transition: the largest errors 10× smaller
                @test maximum(new) < 0.2 * maximum(old)
            end
        end
    end

    rows(pr) = vcat(vec(pr.Rx), vec(pr.Ry), vec(pr.Rz))
    P⊥(b, v) = v .- (b' * v) .* b
    cases = (("legacy, Simpson, cut", (cut = -4.0,), (bm = :legacy, vertical_quadrature = :simpson4)),
             ("legacy, common height, cut", (cut = -4.0,), (bm = :legacy, horizontal_derivative = :common_height)),
             ("legacy, both, no cut", (cut = NOCUT, tau1 = true), (bm = :legacy, NEW...)),
             ("full, both, no cut", (cut = NOCUT, tau1 = true), (bm = :full, NEW...)),
             ("hybrid consistent, both, cut", (cut = -4.0,), (; hyb..., NEW...)),
             ("hybrid consistent, both, no cut", (cut = NOCUT, tau1 = true), (; hyb..., NEW...)),
             ("hybrid consistent, common height, no cut", (cut = NOCUT, tau1 = true), (; hyb..., horizontal_derivative = :common_height)),
             ("hybrid consistent, Simpson, no cut, reliability", (cut = NOCUT, tau1 = true, rel = (-4.0, 3.0, 1e-3)), (; hyb..., vertical_quadrature = :simpson4)),
             ("hybrid frozen, both, no cut, reliability", (cut = NOCUT, tau1 = true, rel = (-4.0, 3.0, 1e-3)), (aniso_beta_star = 0.5, aniso_eps = 0.3, NEW...)))

    @testset "Jacobian, dot test, Aop!, gradient ($name)" for (name, cs, prm) in cases
        pr, u, c = problem(; cs..., prm...)
        kc = pr.kc; rng = MersenneTwister(7)
        dv = 0.01 .* randn(rng, size(pr.Rx)); dv[1, :, :] .= 100.0 .* randn(rng, ny, nx)
        shift(s) = (v = copy(u); @views v[kc+1:nt, :, :] .+= s .* dv[2:end, :, :]; (v, c .+ s .* dv[1, :, :]))
        F(u, c) = (PT.evaluate!(pr, u, c); rows(pr))
        jx, jy, jz = similar(dv), similar(dv), similar(dv)
        F(u, c); PT.Jop!(pr, jx, jy, jz, dv); J = vcat(vec(jx), vec(jy), vec(jz))
        ε = 1e-6
        fd = (F(shift(ε)...) .- F(shift(-ε)...)) ./ 2ε; F(u, c)
        rel = norm(fd .- J) / norm(J)
        wx, wy, wz = randn(rng, size(dv)), randn(rng, size(dv)), randn(rng, size(dv)); wz[end, :, :] .= 0
        out = similar(dv); PT.JTop!(pr, out, wx, wy, wz)
        lhs = sum(jx .* wx) + sum(jy .* wy) + sum(jz .* wz); dot = abs(lhs - sum(dv .* out)) / abs(lhs)
        grel = arel = sym = 0.0
        if PT.faces(pr)
            Φx(u, c) = (PT.evaluate!(pr, u, c); PT.phi(pr))
            gr = similar(dv); F(u, c); PT.wgrad!(pr, gr)
            Φp = Φx(shift(1e-6)...); Φm = Φx(shift(-1e-6)...); F(u, c)
            grel = abs((Φp - Φm) / 2e-6 - 2 * sum(gr .* dv)) / abs(2 * sum(gr .* dv))
            Av = similar(dv); PT.Aop!(pr, Av, dv)
            PT.Jbal!(pr, jx, jy, jz, dv); wn = PT.wnorm2(pr, jx, jy, jz)
            arel = abs(sum(dv .* Av) - wn - sum(pr.ereg .* dv .^ 2)) / abs(sum(dv .* Av))
            dv2 = 0.01 .* randn(rng, size(dv)); A2 = similar(dv); PT.Aop!(pr, A2, dv2)
            sym = abs(sum(dv2 .* Av) - sum(dv .* A2)) / abs(sum(dv .* A2))
            # the face-model rows through JTfull! (weights on (δr̃, δM̃, δ ln β))
            Jf = ntuple(_ -> zeros(size(dv)), 7)
            PT.Jfull!(pr, Jf[1], Jf[2], Jf[3], dv); PT.withM(pr) && PT.Jm!(pr, Jf[4], Jf[5], Jf[6]); pr.bup && PT.Jb!(pr, Jf[7])
            W = ntuple(_ -> randn(rng, size(dv)), 7); foreach(w -> w[pr.n1, :, :] .= 0, W)
            PT.withM(pr) || foreach(a -> W[a] .= 0, 4:7); pr.bup || (W[7] .= 0)
            o2 = similar(dv)
            PT.withM(pr) ? PT.JTfull!(pr, o2, W[1:6]..., pr.bup ? W[7] : nothing) : PT.JTfull!(pr, o2, W[1:3]...)
            l2 = sum(sum(Jf[a] .* W[a]) for a in 1:7); dot = max(dot, abs(l2 - sum(dv .* o2)) / abs(l2))
        end
        @info "no-cut operators: Jacobian" name rel dot grel arel sym nout = pr.nout
        @test rel < 1e-5 && dot < 1e-12
        PT.faces(pr) && @test grel < 1e-4 && arel < 1e-12 && sym < 1e-12
    end

    @testset "column blocks: exact diagonal blocks ($name)" for (name, cs, prm) in cases
        pr, u, c = problem(; cs..., prm..., precond = :block)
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
        @info "no-cut operators: column blocks" name eb
        @test eb <= 1e-10
    end

    @testset "Fourier preconditioner inverts one mode exactly ($name)" for (name, cs, prm) in cases
        # horizontally uniform T and field: every column has the same profile (common heights at the levels themselves)
        lT = repeat(fx.lnT[:, 1, 1], 1, ny, nx); B0 = zeros(size(lT)); Bz = fill(0.02, size(lT))
        pr, u, c = problem(; cs..., prm..., lT = lT, B = (B0, B0, Bz), noise = kc -> 0.02 .* reshape(sin.(1:nt-kc), :, 1, 1))
        PT.setprec!(pr)
        n1 = pr.n1; rng = MersenneTwister(5); r = randn(rng, n1); q = randn(rng, n1)
        v = [r[m] * cos(2π * (i - 1) / nx) + q[m] * sin(4π * (j - 1) / ny) for m in 1:n1, j in 1:ny, i in 1:nx]
        Av = similar(v); PT.Aop!(pr, Av, v)
        x = similar(v); PT.Minv!(pr, x, Av)
        err = maximum(abs, x .- v) / maximum(abs, v)
        @info "no-cut operators: Fourier single mode, M⁻¹A v − v" name err
        @test err <= 1e-5
    end

    args(u, z) = (par, tab, g, fx.lt, fx.lnT, fx.Bx, fx.By, fx.Bz, copy(u), copy(z), dx, dy)
    lnP, z0, _ = PT.column_hse_tau(par, fx.lt, fx.lnT, fx.Bx, fx.By, fx.Bz, tab, g)

    @testset ":auto, explicit legacy operators bit-identical, refusals, config hash" begin
        @test PT.resolve_operator(:auto, :simpson4, :trapezoid, 2, false, (0.0, 0.0)) == :simpson4
        @test PT.resolve_operator(:auto, :simpson4, :trapezoid, 3, false, (0.0, 0.0)) == :trapezoid
        @test PT.resolve_operator(:auto, :common_height, :tau_surface, 2, true, (0.0, 0.0)) == :tau_surface
        @test PT.resolve_operator(:auto, :common_height, :tau_surface, 2, false, (0.1, 0.0)) == :tau_surface
        @test PT.resolve_operator(:trapezoid, :simpson4, :trapezoid, 2, false, (0.0, 0.0)) == :trapezoid
        kw = (balance_model = :anisotropic, hyb..., stop = :gn, max_steps = 4, gn_tol = 1e-5)
        for cut in (-4.0, NOCUT)
            a = PT.solve_tau(args(lnP, z0)...; logtau_cut = cut, kw...)
            b = PT.solve_tau(args(lnP, z0)...; logtau_cut = cut, kw..., vertical_quadrature = :trapezoid, horizontal_derivative = :tau_surface)
            @test a[1] == b[1] && a[2] == b[2] && a[4] == b[4] && a[7].work.cg == b[7].work.cg
        end
        # :auto with a cut: the legacy operators, bit-identical
        lg = String[]
        a = PT.solve_tau(args(lnP, z0)...; logtau_cut = -4.0, kw...)
        b = PT.solve_tau(args(lnP, z0)...; logtau_cut = -4.0, kw..., vertical_quadrature = :auto, horizontal_derivative = :auto, logf = s -> push!(lg, s))
        @test a[1] == b[1] && a[2] == b[2] && a[4] == b[4]
        @test any(s -> occursin("operators: vertical_quadrature trapezoid (auto), horizontal_derivative tau_surface (auto)", s), lg)
        lg = String[]
        r = PT.solve_tau(args(lnP, z0)...; logtau_cut = NOCUT, kw..., vertical_quadrature = :auto, horizontal_derivative = :auto,
                         height_reference = :auto, logf = s -> push!(lg, s))
        @test any(s -> occursin("operators: vertical_quadrature simpson4 (auto), horizontal_derivative common_height (auto)", s), lg)
        @test any(s -> occursin("neighbour heights outside", s), lg)
        # refusals: mass axis, inclined geometry, unknown values, polish, record
        lm0 = fx.lt .+ 1.0
        lnPm, z0m, _ = PT.column_hse_tau(par, lm0, fx.lnT, fx.Bx, fx.By, fx.Bz, tab, g; mass = true)
        for op in ((vertical_quadrature = :simpson4,), (horizontal_derivative = :common_height,))
            @test_throws H.InvalidInput PT.solve_tau(par, tab, g, lm0, fx.lnT, fx.Bx, fx.By, fx.Bz, lnPm, z0m, dx, dy; logtau_cut = -1.5,
                                                     mass = true, op...)
            @test_throws H.InvalidInput PT.solve_tau(args(lnP, z0)...; slant = (0.1, 0.0), op...)
            @test any(occursin("log10 τ axis only", e) for e in H.option_errors(H.PoissonMassOptions(; logm_cut = -1.5, op...), lm0))
            @test any(occursin("inclined", e) for e in H.option_errors(H.PoissonTauOptions(; op...), fx.lt, 0.7; slanted = true))
            @test any(occursin("polish", e) for e in H.option_errors(H.PoissonTauOptions(; polish = 1, op...), fx.lt))
        end
        @test_throws H.InvalidInput PT.solve_tau(args(lnP, z0)...; vertical_quadrature = :simpson8)
        @test any(occursin("horizontal_derivative must be", e) for e in H.option_errors(H.PoissonTauOptions(; horizontal_derivative = :x), fx.lt))
        @test isempty(H.option_errors(H.PoissonMassOptions(; logm_cut = -1.5), lm0))   # :auto on the mass axis: the legacy pair
        @test isempty(H.option_errors(H.PoissonTauOptions(; polish = 1), fx.lt))
        @test any(occursin("step_control must be", e) for e in H.option_errors(H.PoissonTauOptions(; step_control = :x), fx.lt))
        @test PT.resolve_operator(:auto, :trust, :cap, 2, false, (0.0, 0.0)) == :trust && PT.resolve_operator(:auto, :trust, :cap, 5, false, (0.0, 0.0)) == :cap
        # the reliability divides the step regularisation of each ln P level by its R² (the height slot unchanged)
        pa, _, _ = problem(; cut = NOCUT, tau1 = true, (; hyb..., NEW...)...); e0 = copy(pa.ereg)
        Rr = PT.reliability_factors(fx.lt, pa.kc, pa.n1, -4.0, 3.0, 1e-6); PT.reliability!(pa, Rr)
        @test pa.ereg[1] == e0[1] && pa.ereg[2:end] == e0[2:end] ./ PT.level_r2(Rr, pa.n1)[2:end]
        ws = H.prepare_embedded(comm, :mhs_poisson_ltau; axis = fx.lt, x = fx.x, y = fx.y, eos = tab, g = g,
                                column = H.ColumnTauOptions(align = "ptot"), poisson = H.PoissonTauOptions(; logtau_cut = NOCUT, NEW...))
        @test_throws H.InvalidInput H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; record = true)
        H.free_embedded!(ws)
        # config: defaults auto, hashed only when set to another value
        base = "[run]\nmode=\"mhs-poisson-ltau\"\noutput=\"a\"\n[input]\nfile=\"f\"\n[poisson]\nlogtau_cut=-4.0\n"
        c0 = H.parse_config(base)
        @test c0.poisson.vertical_quadrature == "auto" && c0.poisson.horizontal_derivative == "auto"
        @test H.config_hash(H.parse_config(base * "vertical_quadrature=\"auto\"\nhorizontal_derivative=\"auto\"\n")) == H.config_hash(c0)
        @test H.config_hash(H.parse_config(base * "vertical_quadrature=\"simpson4\"\n")) != H.config_hash(c0)
        @test H.config_hash(H.parse_config(base * "horizontal_derivative=\"tau_surface\"\n")) != H.config_hash(c0)
    end

    @testset "no-cut solve with the new operators" begin
        # a smooth cube: the fixture's T and field with their horizontal variations reduced to a tenth (on the fixture itself
        # the no-cut solve does not converge in 200 steps, with either operators); hybrid, consistent β, the reliability of
        # the provisional settings (log10 τ_c −4, p 3, R_min 1e-6), τ = 1 anchor, step_control trust (:auto without a cut)
        lT = fx.lnT; lm = mean(lT; dims = (2, 3)); lTs = lm .+ 0.1 .* (lT .- lm)
        Bs = (0.1 .* fx.Bx, 0.1 .* fx.By, 0.1 .* fx.Bz)
        lnPs, zs, _ = PT.column_hse_tau(par, fx.lt, lTs, Bs..., tab, g)
        Φs = Float64[]; lg = String[]
        r = PT.solve_tau(par, tab, g, fx.lt, lTs, Bs..., copy(lnPs), copy(zs), dx, dy; logtau_cut = NOCUT, balance_model = :anisotropic,
                         hyb..., NEW..., reliability = :logistic, reliability_logtau_c = -4.0, reliability_min = 1e-6,
                         height_reference = :auto, step_control = :auto, stop = :gn, gn_tol = 1e-3, max_steps = 100,
                         on_step = (s, u, z, i) -> push!(Φs, i.phi), logf = s -> push!(lg, s))
        @info "no-cut solve, new operators (smoothed fixture)" r[3] r[4] r[5] r[7].reason r[7].gn_decrement r[7].work.cg lg[end-2]
        @test r[7].reason == :converged && r[7].gn_decrement < 1e-3 && all(diff(vcat(r[3], Φs)) .< 0)
        @test any(s -> occursin("step control: trust (auto)", s), lg)
        @test all(diff(r[2]; dims = 1) .< 0) && all(isfinite, r[1])
    end

    @testset "checkpoint and resume with the new operators (embedded API, no cut)" begin
        o = H.PoissonTauOptions(; logtau_cut = NOCUT, gn_tol = 1e-10, balance_model = :anisotropic, hyb..., max_steps = 5)
        mk(o) = H.prepare_embedded(comm, :mhs_poisson_ltau; axis = fx.lt, x = fx.x, y = fx.y, eos = tab, g = g,
                                   column = H.ColumnTauOptions(align = "ptot"), poisson = o)
        solve(o; kw...) = (ws = mk(o); r = H.snapshot(H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; kw...)); H.free_embedded!(ws); r)
        sts = Dict{Int,Any}(); phis = Dict{Int,Float64}()
        a = solve(o; checkpoint = (every = 1, stop = "", write = d -> (phis[d.step] = d.phi; sts[d.step] = deepcopy(d))))
        @test a.status.valid && a.status.steps >= 4 && a.status.stats["height_reference"] == "tau1"
        d = sts[2]; p2 = Dict{Int,Float64}()
        r = solve(o; start = :given, start_state = (lnP = copy(d.u), z = copy(d.z)), resume = d,
                  checkpoint = (every = 1, stop = "", write = d -> (p2[d.step] = d.phi)))
        @test r.lnP == a.lnP && r.z == a.z && r.status.phi == a.status.phi && r.status.steps == a.status.steps
        @test all(p2[s] == phis[s] for s in keys(p2)) && !isempty(p2)
        # the legacy operators give another Φ at the checkpointed state: refused
        ws = mk(H.PoissonTauOptions(; logtau_cut = NOCUT, gn_tol = 1e-10, balance_model = :anisotropic, hyb..., max_steps = 5,
                                     vertical_quadrature = :trapezoid, horizontal_derivative = :tau_surface))
        @test_throws Exception H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; start = :given,
                                                 start_state = (lnP = copy(d.u), z = copy(d.z)), resume = d)
        H.free_embedded!(ws)
    end

    @testset "no allocation added per operator application" begin
        function allocs(pr, u, c)
            v = 0.01 .* randn(MersenneTwister(3), size(pr.Rx)); o = similar(v); jx, jy, jz = similar(v), similar(v), similar(v)
            h = ntuple(_ -> similar(v), 4)
            PT.setprec!(pr)
            for _ in 1:3
                PT.Aop!(pr, o, v); PT.Minv!(pr, o, v); PT.Jbal!(pr, jx, jy, jz, v); PT.evaluate!(pr, u, c)
                PT.JTfull!(pr, o, jx, jy, jz, h...); PT.wgrad!(pr, o)
            end
            (A = @allocated(PT.Aop!(pr, o, v)), M = @allocated(PT.Minv!(pr, o, v)), J = @allocated(PT.Jbal!(pr, jx, jy, jz, v)),
             JT = @allocated(PT.JTfull!(pr, o, jx, jy, jz, h...)), E = @allocated(PT.evaluate!(pr, u, c)), G = @allocated(PT.wgrad!(pr, o)))
        end
        old = allocs(problem(; cut = NOCUT, tau1 = true, hyb...)...)
        new = allocs(problem(; cut = NOCUT, tau1 = true, hyb..., NEW...)...)
        @info "bytes per call (hybrid, no cut): legacy operators, new operators" old new
        for k in (:A, :M, :J, :JT, :E, :G)
            @test getproperty(new, k) <= getproperty(old, k)
        end
    end
end

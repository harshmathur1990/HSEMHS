# [poisson] start_file of mhs-poisson-ltau, -logm (solve_embedded!(...; start = :given)): the solve starts from an earlier
# output of the same cube, ln P on every level (the fixed cut pressure is the file's) and the heights at and above the
# cut. A converged solution restarted with its own weights starts at its Φ and stops at once; a restart with a higher cut
# keeps the file's pressure there; a file of another axis, x, y or view is refused; the start is forward only.

@isdefined(ETABLE) || include("embedded_helpers.jl")

@testset "start file" begin
    comm = MPI.COMM_WORLD
    tab = H.load_table(ETABLE)
    fx = load_tau_fixture("11x12", Colon())
    g = 274.0; nt, ny, nx = size(fx.lnT)
    lm0 = fx.lt .+ 1.0                                        # the mass axis of test_logm
    popt(cut; kw...) = H.PoissonTauOptions(; logtau_cut = cut, max_steps = 60, gn_tol = 1e-7, kw...)
    mk(o; mass = false) = H.prepare_embedded(comm, mass ? :mhs_poisson_logm : :mhs_poisson_ltau; axis = mass ? lm0 : fx.lt,
                                             x = fx.x, y = fx.y, eos = tab, g = g, column = H.ColumnTauOptions(align = "ptot"),
                                             poisson = o)
    solve!(ws; kw...) = H.snapshot(H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; kw...))

    @testset "restart from the converged state ($(mass ? "mass" : "τ") axis, height_reference $hr)" for (mass, hr) in
            ((false, :cut), (false, :tau1), (true, :cut))
        o = mass ? H.PoissonMassOptions(logm_cut = -1.5, max_steps = 60, gn_tol = 1e-7, height_reference = hr) : popt(-4.0; height_reference = hr)
        ws = mk(o; mass = mass)
        a = solve!(ws)
        @test a.status.valid && a.status.reason == :converged
        st = (lnP = copy(a.lnP), z = copy(a.z))
        b = solve!(ws; start = :given, start_state = st)              # weights formed at the given start (medians)
        H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz); H.set_layer_scales!(ws, H.layer_scales(ws))   # those of the first solve
        c = solve!(ws; start = :given, start_state = st)
        @info "start file: restart of a converged solve" mass hr a.status.phi a.status.steps b.status.phi0 b.status.steps c.status.phi0 c.status.steps
        @test b.status.stats["start"] == "given" && b.status.valid && c.status.valid
        @test c.status.phi0 ≈ a.status.phi rtol = 1e-9           # same state, same weights: the converged Φ
        @test c.status.steps <= 2 && c.status.reason == :converged   # gn_consec = 2 small steps confirm the stop
        @test maximum(abs, c.lnP .- a.lnP) < 1e-5
        # weights from the medians of the given start (the default, as in the driver): another Φ, whose minimum is near
        @test b.status.phi0 ≈ a.status.phi rtol = 0.15
        @test maximum(abs, b.lnP .- a.lnP) < 0.05
        H.free_embedded!(ws)
    end

    @testset "forward only, and start_state only with start = :given" begin
        ws = mk(popt(-4.0))
        a = solve!(ws)
        st = (lnP = copy(a.lnP), z = copy(a.z))
        @test_throws H.InvalidInput H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; start = :given, start_state = st, record = true)
        @test_throws H.InvalidInput H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; start = :given)
        @test_throws H.InvalidInput H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; start_state = st)
        @test_throws H.InvalidInput H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; start = :given,
                                                      start_state = (lnP = st.lnP[2:end, :, :], z = st.z))
        H.free_embedded!(ws)
    end

    @testset "config: start_file in the hash only when set" begin
        base = "[run]\nmode=\"mhs-poisson-ltau\"\noutput=\"a\"\n[input]\nfile=\"f\"\n[poisson]\nlogtau_cut=-4.0\n"
        c0 = H.parse_config(base)
        @test H.config_hash(H.parse_config(base * "start_file=\"\"\n")) == H.config_hash(c0)
        @test H.config_hash(H.parse_config(base * "start_file=\"out.h5\"\n")) != H.config_hash(c0)
    end

    @testset "driver: restart from a file, a higher cut, mismatches refused" begin
        mktempdir() do d
            inp = joinpath(d, "in.h5"); inm = joinpath(d, "inm.h5")
            for (p, ax) in ((inp, "log10tau500" => fx.lt), (inm, "log10m" => lm0))
                h5open(p, "w") do f
                    f[first(ax)] = last(ax); f["x"] = fx.x; f["y"] = fx.y
                    f["temperature"] = exp.(fx.lnT); f["B_x"] = fx.Bx; f["B_y"] = fx.By; f["B_z"] = fx.Bz
                end
            end
            function runc(name; mode = "mhs-poisson-ltau", input = inp, cut = "logtau_cut = -4.0", extra = "", view = "")
                out = joinpath(d, "$name.h5"); cfg = joinpath(d, "$name.toml")
                write(cfg, """
                    [run]
                    mode = "$mode"
                    output = "$out"
                    overwrite = true
                    [input]
                    file = "$input"
                    [physics]
                    g = $g
                    [eos]
                    table_file = "$ETABLE"
                    [tau_grid]
                    align = "ptot"
                    [poisson]
                    $cut
                    max_steps = 60
                    gn_tol = 1e-7
                    $extra
                    $view
                    """)
                b0 = BLAS.get_num_threads()
                code = try
                    cd(() -> H.run_config(cfg), joinpath(@__DIR__, ".."))
                finally
                    BLAS.set_num_threads(b0)
                end
                return code, out
            end
            at(p, k) = h5open(f -> read(attributes(f)[k]), p)
            tg(p, nm; grp = "tau_grid") = h5open(f -> permutedims(read(f["$grp/$nm"]), (3, 2, 1)), p)
            r4, o4 = runc("cut4")
            @test r4 == 0
            # (1) its own output, the same cut: Φ with the weights of the converged state (the layer medians there, not
            # at the column HSE as in the first run; the exact restart with fixed weights is tested above), a near minimum
            rs, os = runc("same"; extra = "start_file = \"$o4\"")
            @test rs == 0
            @info "start file: driver restart, same cut" at(o4, "phi_end") at(o4, "steps") at(os, "phi_start") at(os, "steps") maximum(abs, log.(tg(os, "Pgas")) .- log.(tg(o4, "Pgas")))
            @test at(os, "phi_start") ≈ at(o4, "phi_end") rtol = 0.15
            @test at(os, "steps") < at(o4, "steps")
            @test maximum(abs, log.(tg(os, "Pgas")) .- log.(tg(o4, "Pgas"))) < 0.05
            # (2) a higher cut from the cut solution: the pressure at the new cut (and above it) is the file's
            r5, o5 = runc("cut5"; cut = "logtau_cut = -5.0", extra = "start_file = \"$o4\"")
            @test r5 in (0, 2)
            k5 = argmin(abs.(fx.lt .+ 5.0)); k4 = argmin(abs.(fx.lt .+ 4.0))
            @test at(o5, "logtau_cut") ≈ fx.lt[k5]
            P4, P5 = tg(o4, "Pgas"), tg(o5, "Pgas")
            @test maximum(abs, P5[1:k5, :, :] ./ P4[1:k5, :, :] .- 1) < 1e-13
            @info "start file: cut -5 from cut -4" at(o5, "phi_start") at(o5, "phi_end") at(o5, "steps") maximum(abs, log.(P5[k5+1:k4, :, :] ./ P4[k5+1:k4, :, :]))
            # above the old cut the file holds the column HSE, so that cut pressure is a fresh run's too; a lower cut from
            # a -5 solution instead fixes the solved pressure of the file at -4, not the column HSE's
            r5c, o5c = runc("cut5c"; cut = "logtau_cut = -5.0")
            @test r5c in (0, 2)
            @test maximum(abs, tg(o5c, "Pgas")[k5, :, :] ./ P4[k5, :, :] .- 1) < 1e-13
            r45, o45 = runc("cut4from5"; extra = "start_file = \"$o5c\"")
            @test r45 in (0, 2)
            P5c, P45 = tg(o5c, "Pgas"), tg(o45, "Pgas")
            @test maximum(abs, P45[1:k4, :, :] ./ P5c[1:k4, :, :] .- 1) < 1e-13
            @info "start file: cut -4 from cut -5" at(o45, "steps") maximum(abs, log.(P45[k4, :, :] ./ P4[k4, :, :]))
            @test maximum(abs, log.(P45[k4, :, :] ./ P4[k4, :, :])) > 1e-6
            # (3) mismatched files are invalid input (exit 4); a missing file too
            bad = joinpath(d, "badstart.h5")
            function badrun(edit)
                cp(o4, bad; force = true)
                h5open(edit, bad, "r+")
                return first(runc("bad"; extra = "start_file = \"$bad\""))
            end
            @test badrun(f -> (o = read(f["tau_grid/logtau500"]); HDF5.delete_object(f, "tau_grid/logtau500"); f["tau_grid/logtau500"] = o .+ 1e-6)) == 4
            @test badrun(f -> (o = read(f["tau_grid/logtau500"]); HDF5.delete_object(f, "tau_grid/logtau500"); f["tau_grid/logtau500"] = o[1:end-1])) == 4
            @test badrun(f -> (o = read(f["coords/x_m"]); HDF5.delete_object(f, "coords/x_m"); f["coords/x_m"] = o .+ 1.0)) == 4
            @test badrun(f -> (o = read(f["coords/y_m"]); HDF5.delete_object(f, "coords/y_m"); f["coords/y_m"] = o[1:end-1])) == 4
            @test badrun(f -> (HDF5.delete_attribute(f, "view_mu"); attributes(f)["view_mu"] = 0.5)) == 4
            @test badrun(f -> HDF5.delete_object(f, "tau_grid/z_m")) == 4
            @test first(runc("bad"; extra = "start_file = \"$(joinpath(d, "none.h5"))\"")) == 4
            @test first(runc("badm"; mode = "mhs-poisson-logm", input = inm, cut = "logm_cut = -1.5", extra = "start_file = \"$o4\"")) == 4
            # the mass axis: its own output, the same cut
            rm4, om4 = runc("m4"; mode = "mhs-poisson-logm", input = inm, cut = "logm_cut = -1.5")
            @test rm4 == 0
            rms, oms = runc("ms"; mode = "mhs-poisson-logm", input = inm, cut = "logm_cut = -1.5", extra = "start_file = \"$om4\"")
            @test rms == 0 && at(oms, "steps") < at(om4, "steps")
            @test maximum(abs, log.(tg(oms, "Pgas"; grp = "mass_grid")) .- log.(tg(om4, "Pgas"; grp = "mass_grid"))) < 0.05
        end
    end
end

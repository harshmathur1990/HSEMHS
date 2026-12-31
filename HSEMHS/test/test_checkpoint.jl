# Checkpoint, stop file and resume of mhs-poisson-ltau, -logm (PoissonTau.solve_tau `checkpoint`, `resume`; [poisson]
# checkpoint_every, resume, `<output>.stop`). A solve resumed from its checkpoint after step k takes the same steps as
# the uninterrupted solve: Φ per step, the final ln P and heights bitwise (same ranks and threads); legacy and hybrid
# consistent, both height references, τ axis (one mass-axis run). The checkpoint is a valid start_file; the stop file
# ends the solve after the step with reason user_stop, output and checkpoint written, exit 0; mismatched or incomplete
# checkpoints are refused; off by default (config hash unchanged, no file); the stop-file test does not allocate.

@isdefined(ETABLE) || include("embedded_helpers.jl")

@testset "checkpoint and resume" begin
    comm = MPI.COMM_WORLD
    tab = H.load_table(ETABLE)
    fx = load_tau_fixture("11x12", Colon())
    g = 274.0; lm0 = fx.lt .+ 1.0
    N, k = 6, 3
    hyb = (balance_model = :anisotropic, aniso_eps = 0.3, beta_update = :consistent)
    cases = (("legacy", :cut, NamedTuple()), ("legacy", :tau1, NamedTuple()), ("hybrid", :cut, hyb),
             ("hybrid", :tau1, merge(hyb, (lm = :gain, forcing = :ew, precond = :switch))))
    popt(hr, extra; mass = false, kw...) = mass ?
        H.PoissonMassOptions(; logm_cut = -1.5, gn_tol = 1e-10, height_reference = hr, extra..., kw...) :
        H.PoissonTauOptions(; logtau_cut = -4.0, gn_tol = 1e-10, height_reference = hr, extra..., kw...)
    mk(o; mass = false) = H.prepare_embedded(comm, mass ? :mhs_poisson_logm : :mhs_poisson_ltau; axis = mass ? lm0 : fx.lt,
                                             x = fx.x, y = fx.y, eos = tab, g = g, column = H.ColumnTauOptions(align = "ptot"),
                                             poisson = o)
    # a solve recording Φ and the full solver state after every step (the checkpoint writer, in memory)
    function rsolve(o; kw...)
        ws = mk(o); phis = Dict{Int,Float64}(); sts = Dict{Int,Any}()
        ck = (every = 1, stop = "", write = d -> (phis[d.step] = d.phi; sts[d.step] = deepcopy(d)))
        r = H.snapshot(H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; checkpoint = ck, kw...))
        H.free_embedded!(ws)
        return r, phis, sts
    end

    @testset "resume == uninterrupted, embedded API ($bm, height_reference $hr)" for (bm, hr, extra) in cases
        a, pa, sa = rsolve(popt(hr, extra; max_steps = N))
        Na = a.status.steps
        @test a.status.valid && Na > k
        ka = filter(>(k), sort(collect(keys(pa))))                 # a step that converges writes nothing: Φ of the last from status
        b, pb, sb = rsolve(popt(hr, extra; max_steps = k))
        @test b.status.steps == k && all(pb[s] == pa[s] for s in 1:k)
        d = sb[k]
        @test d.reason == :checkpoint && d.step == k && d.phi == pa[k]
        r, pr_, _ = rsolve(popt(hr, extra; max_steps = N); start = :given, start_state = (lnP = copy(d.u), z = copy(d.z)), resume = d)
        dphi = maximum(abs(pr_[s] / pa[s] - 1) for s in ka; init = 0.0)
        @info "checkpoint: resumed vs uninterrupted (embedded)" bm hr dphi maximum(abs, r.lnP .- a.lnP) maximum(abs, r.z .- a.z)
        @test r.status.stats["start"] == "resume" && r.status.steps == Na && r.status.reason == a.status.reason
        @test sort(collect(keys(pr_))) == ka && !isempty(ka)
        @test all(pr_[s] == pa[s] for s in ka)                 # bitwise: the same evaluations in the same order
        @test r.lnP == a.lnP && r.z == a.z && r.status.phi == a.status.phi && r.status.phi0 == a.status.phi0
        @test r.status.lm_mu == a.status.lm_mu
    end

    @testset "resume refusals of the API" begin
        o = popt(:cut, NamedTuple(); max_steps = 2)
        _, _, sa = rsolve(o); d = sa[1]
        ws = mk(o)
        st = (lnP = copy(d.u), z = copy(d.z))
        @test_throws H.InvalidInput H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; resume = d)   # needs start = :given
        @test_throws H.InvalidInput H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; start = :given, start_state = st,
                                                      resume = d, record = true)
        st2 = (lnP = copy(d.u), z = copy(d.z)); st2.lnP[end, :, :] .+= 1e-3       # another state: Φ not the checkpoint's
        @test_throws H.InvalidInput H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; start = :given, start_state = st2, resume = d)
        H.free_embedded!(ws)
        wz = H.prepare_embedded(comm, :column_hse_ltau; axis = fx.lt, x = fx.x, y = fx.y, eos = tab, g = g,
                                column = H.ColumnTauOptions(align = "ptot"))
        @test_throws H.InvalidInput H.solve_embedded!(wz, fx.lnT, fx.Bx, fx.By, fx.Bz;
                                                      checkpoint = (every = 1, stop = "", write = d -> nothing))
        H.free_embedded!(wz)
    end

    @testset "the stop-file test does not allocate; an ordinary step allocates as before" begin
        par = H.slab_par(comm, length(fx.x), length(fx.y), length(fx.lt))
        mktempdir() do dd
            p = joinpath(dd, "out.h5.stop")
            f(par, p) = H.PoissonTau.stop_requested(par, p)
            f(par, p); f(par, "")
            @test (@allocated f(par, p)) == 0 && !f(par, p)
            touch(p); f(par, p)
            @test (@allocated f(par, p)) == 0 && f(par, p)
            # whole solves of N steps: no checkpoint, and every = 0 with a stop file path that does not exist
            o = popt(:cut, hyb; max_steps = N)
            ws = mk(o)
            sv(ck) = H.solve_embedded!(ws, fx.lnT, fx.Bx, fx.By, fx.Bz; checkpoint = ck)
            ck = (every = 0, stop = joinpath(dd, "none.stop"), write = d -> error("no write expected"))
            sv(nothing); sv(ck)
            a0 = @allocated sv(nothing); a1 = @allocated sv(ck)
            @info "checkpoint: allocations of a $N-step solve without / with the checkpoint hook (every = 0)" a0 a1 (a1 - a0)
            @test abs(a1 - a0) <= 4096
            H.free_embedded!(ws)
        end
    end

    # ---- driver: files ----
    mktempdir() do d
        inp = joinpath(d, "in.h5"); inm = joinpath(d, "inm.h5")
        for (p, ax) in ((inp, "log10tau500" => fx.lt), (inm, "log10m" => lm0))
            h5open(p, "w") do f
                f[first(ax)] = last(ax); f["x"] = fx.x; f["y"] = fx.y
                f["temperature"] = exp.(fx.lnT); f["B_x"] = fx.Bx; f["B_y"] = fx.By; f["B_z"] = fx.Bz
            end
        end
        tomlv(v) = v isa Symbol ? "\"$v\"" : string(v)
        opts(extra) = join(["$kk = $(tomlv(v))" for (kk, v) in pairs(extra)], "\n")
        function runc(name; mode = "mhs-poisson-ltau", input = inp, cut = "logtau_cut = -4.0", steps = N, extra = "", overwrite = true)
            out = joinpath(d, "$name.h5"); cfg = joinpath(d, "$name.toml")
            write(cfg, """
                [run]
                mode = "$mode"
                output = "$out"
                overwrite = $overwrite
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
                max_steps = $steps
                gn_tol = 1e-10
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
        ckp(o) = H.checkpoint_path(o)
        same_out(p, q; grp = "tau_grid") = all(rd(p, "$grp/$nm") == rd(q, "$grp/$nm") for nm in ("Pgas", "z_m", "rho", "z_tau1_m"))

        @testset "driver: k steps, then resume from the checkpoint to N ($bm, height_reference $hr)" for (bm, hr, extra) in cases
            x = opts(merge(extra, (height_reference = hr,)))
            ra, oa = runc("a_$(bm)_$hr"; extra = x)
            @test ra in (0, 2) && at(oa, "steps") > k
            @test !isfile(ckp(oa))                                        # off by default
            rb, ob = runc("b_$(bm)_$hr"; steps = k, extra = x * "\ncheckpoint_every = $k")
            ck = ckp(ob)
            @test rb == 2 && isfile(ck) && !isfile(ck * ".tmp")
            @test at(ck, "ckpt_step") == k && at(ck, "ckpt_reason") == "checkpoint" && at(ck, "stop_reason") == "checkpoint"
            @test same_out(ck, ob)                                       # the output format, gauged as the final output
            @test maximum(abs, rd(ck, "checkpoint/lnP") .- log.(rd(ob, "tau_grid/Pgas"))) < 1e-13   # ln P itself, not via Pgas
            @test h5open(f -> haskey(attributes(f), "config_hash") && haskey(attributes(f), "wall_time"), ck)
            bm == "hybrid" && @test all(nm -> h5open(f -> haskey(f, "checkpoint/$nm"), ck), ("sf", "bfx", "bfy", "bfz", "beta"))
            rr, or = runc("r_$(bm)_$hr"; extra = x * "\nstart_file = \"$ck\"\nresume = true")
            dz = maximum(abs, rd(or, "tau_grid/z_m") .- rd(oa, "tau_grid/z_m"))
            @info "checkpoint: driver resume vs uninterrupted" bm hr at(oa, "phi_end") at(or, "phi_end") dz
            @test rr == ra && at(or, "steps") == at(oa, "steps") && at(or, "resumed_after_step") == k && at(or, "stop_reason") == at(oa, "stop_reason")
            @test same_out(or, oa) && at(or, "phi_end") == at(oa, "phi_end") && at(or, "phi_start") == at(oa, "phi_start")
            # (c) the checkpoint as a plain start_file: a new solve from that state (its own weights)
            rc, oc = runc("c_$(bm)_$hr"; extra = x * "\nstart_file = \"$ck\"")
            @test rc in (0, 2)
        end

        @testset "driver: the mass axis" begin
            mc = "logm_cut = -1.5"
            ra, oa = runc("ma"; mode = "mhs-poisson-logm", input = inm, cut = mc)
            rb, ob = runc("mb"; mode = "mhs-poisson-logm", input = inm, cut = mc, steps = k, extra = "checkpoint_every = $k")
            rr, or = runc("mr"; mode = "mhs-poisson-logm", input = inm, cut = mc, extra = "start_file = \"$(ckp(ob))\"\nresume = true")
            @test ra == 2 && rb == 2 && rr == 2
            @test same_out(ckp(ob), ob; grp = "mass_grid") && rd(ckp(ob), "mass_grid/logtau500") == rd(ob, "mass_grid/logtau500")
            @test same_out(or, oa; grp = "mass_grid") && at(or, "phi_end") == at(oa, "phi_end")
        end

        @testset "driver: stop file" begin
            x = opts(merge(hyb, (height_reference = :tau1,)))
            _, oa = runc("sa"; extra = x)
            out = joinpath(d, "s.h5"); touch(H.stop_path(out))
            rs, os = runc("s"; extra = x)
            @test os == out && rs == 0                                     # a requested stop exits 0
            @test at(os, "stop_reason") == "user_stop" && at(os, "steps") == 1 && !isfile(H.stop_path(out))
            @test isfile(ckp(os)) && at(ckp(os), "ckpt_reason") == "user_stop" && at(ckp(os), "ckpt_step") == 1
            @test same_out(ckp(os), os)
            rr, or = runc("sr"; extra = x * "\nstart_file = \"$(ckp(os))\"\nresume = true")
            @test rr == 2 && same_out(or, oa) && at(or, "phi_end") == at(oa, "phi_end")
        end

        @testset "driver: refusals (exit 4)" begin
            _, ol = runc("fl"; steps = 2, extra = "checkpoint_every = 2")
            _, oh = runc("fh"; steps = 2, extra = opts(hyb) * "\ncheckpoint_every = 2")
            res(ck; extra = "", kw...) = first(runc("bad"; extra = extra * "\nstart_file = \"$ck\"\nresume = true", kw...))
            @test res(ckp(ol); extra = opts(hyb)) == 4                    # another balance model
            @test res(ckp(oh); extra = opts(merge(hyb, (aniso_eps = 0.2,)))) == 4   # another model parameter
            @test res(ckp(oh)) == 4
            @test res(ckp(ol); cut = "logtau_cut = -5.0") == 4             # another cut
            @test res(ckp(ol); extra = "height_reference = \"tau1\"") == 4
            @test res(ckp(ol); mode = "mhs-poisson-logm", input = inm, cut = "logm_cut = -1.5") == 4   # another axis
            @test res(ol) == 4                                             # a final output: no objective data
            bad = joinpath(d, "badck.h5")
            function edited(edit)
                cp(ckp(ol), bad; force = true); h5open(edit, bad, "r+"); return bad
            end
            @test res(edited(f -> HDF5.delete_object(f, "checkpoint/wc"))) == 4
            @test res(edited(f -> HDF5.delete_object(f, "checkpoint/lnP"))) == 4
            @test res(edited(f -> (o = read(f["coords/x_m"]); HDF5.delete_object(f, "coords/x_m"); f["coords/x_m"] = o .+ 1.0))) == 4   # another grid
            @test res(edited(f -> (o = read(f["tau_grid/T"]); HDF5.delete_object(f, "tau_grid/T"); f["tau_grid/T"] = o .* (1 + 1e-9)))) == 4
            @test res(edited(f -> (o = read(f["tau_grid/Bz"]); HDF5.delete_object(f, "tau_grid/Bz"); f["tau_grid/Bz"] = o .+ 1e-6))) == 4
            @test res(edited(f -> (HDF5.delete_attribute(f, "ckpt_phi"); attributes(f)["ckpt_phi"] = at(ckp(ol), "ckpt_phi") * 1.01))) == 4
            cp(ckp(oh), bad; force = true); h5open(f -> HDF5.delete_object(f, "checkpoint/beta"), bad, "r+")
            @test res(bad; extra = opts(hyb)) == 4                         # face model without its β
            @test first(runc("bad"; extra = "resume = true")) == 4          # resume without start_file
            @test first(runc("bad"; extra = "checkpoint_every = -1")) == 4
            # an existing checkpoint is not replaced without run.overwrite (it may be the one to resume from)
            touch(ckp(joinpath(d, "keep.h5")))
            @test first(runc("keep"; extra = "checkpoint_every = 2", overwrite = false)) == 4
            @test first(runc("zmode"; mode = "mhs-poisson-z", extra = "checkpoint_every = 2")) == 4
        end
    end

    @testset "config: checkpoint_every and resume in the hash only when set" begin
        base = "[run]\nmode=\"mhs-poisson-ltau\"\noutput=\"a\"\n[input]\nfile=\"f\"\n[poisson]\nlogtau_cut=-4.0\n"
        c0 = H.parse_config(base)
        @test c0.poisson.checkpoint_every == 0 && c0.poisson.resume == false
        @test H.config_hash(H.parse_config(base * "checkpoint_every=0\nresume=false\n")) == H.config_hash(c0)
        @test H.config_hash(H.parse_config(base * "checkpoint_every=5\n")) != H.config_hash(c0)
        @test H.config_hash(H.parse_config(base * "resume=true\n")) != H.config_hash(c0)
        @test H.checkpoint_path("/a/b/out.h5") == "/a/b/out.ckpt.h5" && H.stop_path("/a/b/out.h5") == "/a/b/out.h5.stop"
    end
end

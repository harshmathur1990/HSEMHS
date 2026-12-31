# Multi-rank checkpoint and resume of the mhs-poisson-ltau driver; run with `mpiexec -n R julia --project -t 2
# test/mpi/mpi_checkpoint.jl`. Every rank runs the driver; the checkpoint is written collectively by the output writer.
# A solve resumed from its checkpoint after step k ends bitwise where the uninterrupted one does (same R); the stop file
# (tested on rank 0) stops every rank after the same step.
using Test
using HSEMHS
using MPI
using HDF5
using LinearAlgebra

const H = HSEMHS
BLAS.set_num_threads(1)
H.ensure_mpi()
include(joinpath(@__DIR__, "..", "embedded_helpers.jl"))

const comm = MPI.COMM_WORLD
const R = MPI.Comm_size(comm)
const me = MPI.Comm_rank(comm)

ts = @testset "checkpoint MPI n=$R" begin
    fx = load_tau_fixture("11x12", Colon())
    d = MPI.bcast(me == 0 ? mktempdir() : "", 0, comm)
    inp = joinpath(d, "in.h5")
    if me == 0
        h5open(inp, "w") do f
            f["log10tau500"] = fx.lt; f["x"] = fx.x; f["y"] = fx.y
            f["temperature"] = exp.(fx.lnT); f["B_x"] = fx.Bx; f["B_y"] = fx.By; f["B_z"] = fx.Bz
        end
    end
    MPI.Barrier(comm)
    hyb = "balance_model = \"anisotropic\"\naniso_eps = 0.3\nbeta_update = \"consistent\"\nheight_reference = \"tau1\""
    function runc(name; steps = 6, extra = "")
        out = joinpath(d, "$name.h5"); cfg = joinpath(d, "$name.toml")
        me == 0 && write(cfg, """
            [run]
            mode = "mhs-poisson-ltau"
            output = "$out"
            overwrite = true
            [input]
            file = "$inp"
            [physics]
            g = 274.0
            [eos]
            table_file = "$ETABLE"
            [tau_grid]
            align = "ptot"
            [poisson]
            logtau_cut = -4.0
            max_steps = $steps
            gn_tol = 1e-10
            $hyb
            $extra
            """)
        MPI.Barrier(comm)
        code = cd(() -> H.run_config(cfg), joinpath(@__DIR__, "..", ".."))
        BLAS.set_num_threads(1)
        return code, out
    end
    rd(p, nm) = h5open(f -> read(f[nm]), p)
    at(p, k) = h5open(f -> read(attributes(f)[k]), p)
    same(p, q) = all(rd(p, "tau_grid/$nm") == rd(q, "tau_grid/$nm") for nm in ("Pgas", "z_m", "rho")) && at(p, "phi_end") == at(q, "phi_end")
    ra, oa = runc("a")
    rb, ob = runc("b"; steps = 3, extra = "checkpoint_every = 3")
    rr, or = runc("r"; extra = "start_file = \"$(H.checkpoint_path(ob))\"\nresume = true")
    me == 0 && touch(H.stop_path(joinpath(d, "s.h5"))); MPI.Barrier(comm)
    rs, os = runc("s")
    rq, oq = runc("q"; extra = "start_file = \"$(H.checkpoint_path(os))\"\nresume = true")
    @test ra in (0, 2) && rb == 2 && rr == ra && rs == 0 && rq == ra
    if me == 0
        @test at(H.checkpoint_path(ob), "ranks") == R && at(H.checkpoint_path(ob), "ckpt_step") == 3
        @test same(or, oa) && at(or, "steps") == at(oa, "steps")
        @test at(os, "stop_reason") == "user_stop" && at(os, "steps") == 1 && !isfile(H.stop_path(os))
        @test same(oq, oa)
        println("  n=$R checkpoint: resumed == uninterrupted: ", same(or, oa), "; after a stop file: ", same(oq, oa))
        rm(d; recursive = true)
    end
end

MPI.Barrier(comm)
MPI.Finalize()

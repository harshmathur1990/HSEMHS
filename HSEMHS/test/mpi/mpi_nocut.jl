# Multi-rank checks of vertical_quadrature = :simpson4 and horizontal_derivative = :common_height (no cut, hybrid,
# consistent β, reliability): the residuals, Φ, J v, Jᵀ w, Aop!, the gradient, both preconditioners and a short solve on
# R ranks (x slabs, the neighbour columns of the slab edges through the x halos) against the same problem on one rank
# (each rank solves the whole fixture on MPI.COMM_SELF and compares its own slab). Run with
# `mpiexec -n R julia --project -t 2 test/mpi/mpi_nocut.jl` (R = 2, 3, 4).
using Test
using HSEMHS
using MPI
using HDF5
using LinearAlgebra
using Printf
using Random

const H = HSEMHS
BLAS.set_num_threads(1)
H.ensure_mpi()
include(joinpath(@__DIR__, "..", "embedded_helpers.jl"))

const comm = MPI.COMM_WORLD
const R = MPI.Comm_size(comm)
const me = MPI.Comm_rank(comm)
gmaxv(x) = MPI.Allreduce(Float64(x), max, comm)

ts = @testset "no-cut operators, MPI n=$R" begin
    PT = H.PoissonTau
    tab = H.load_table(ETABLE)
    fall = load_tau_fixture("11x12", Colon())
    nt, ny, NX = size(fall.lnT)
    ir = H.slab_range(NX, R, me)
    dx = fall.x[2] - fall.x[1]; dy = fall.y[2] - fall.y[1]; g = 274.0
    NOCUT = fall.lt[2]; k0 = argmin(abs.(fall.lt))
    prm = (balance_model = :anisotropic, aniso_beta_star = 0.5, aniso_eps = 0.3, beta_update = :consistent,
           vertical_quadrature = :simpson4, horizontal_derivative = :common_height)
    function problem(c, sl, precond)
        par = H.slab_par(c, NX, ny, nt)
        lT = fall.lnT[:, :, sl]; Bx = fall.Bx[:, :, sl]; By = fall.By[:, :, sl]; Bz = fall.Bz[:, :, sl]
        lnP, z0, _ = PT.column_hse_tau(par, fall.lt, lT, Bx, By, Bz, tab, g)
        pr, cc = PT.tp_setup(par, tab, g, fall.lt, lT, Bx, By, Bz, z0, dx, dy; logtau_cut = NOCUT, precond = precond, prm...)
        u = copy(lnP); @views u[pr.kc+1:end, :, :] .+= 0.02 .* randn(MersenneTwister(11), nt - pr.kc, ny, NX)[:, :, sl]
        PT.evaluate!(pr, u, cc); pr.kref = k0; cc = pr.z[k0, :, :]
        PT.evaluate!(pr, u, cc); PT.tp_weights!(pr, g, dx); PT.face_scales!(pr); PT.face_fields!(pr, u)
        PT.reliability!(pr, PT.reliability_factors(fall.lt, pr.kc, pr.n1, -4.0, 3.0, 1e-3))
        Φ = PT.evaluate!(pr, u, cc)[1]
        v = 0.01 .* randn(MersenneTwister(5), pr.n1, ny, NX)[:, :, sl]; v[1, :, :] .*= 1e4
        w = randn(MersenneTwister(6), pr.n1, ny, NX)[:, :, sl]; w[pr.n1, :, :] .= 0
        jx, jy, jz = similar(v), similar(v), similar(v); PT.Jop!(pr, jx, jy, jz, v)
        jt = similar(v); PT.JTop!(pr, jt, w, w, w)
        A = similar(v); PT.Aop!(pr, A, v); gr = similar(v); PT.wgrad!(pr, gr)
        PT.setprec!(pr); M = similar(v); PT.Minv!(pr, M, v)
        return (Φ = Φ, Rx = copy(pr.Rx), Ry = copy(pr.Ry), Rz = copy(pr.Rz), z = copy(pr.z), jx = jx, jy = jy, jz = jz, jt = jt,
                A = A, g = gr, M = M, nout = copy(pr.nout))
    end
    for precond in (:fourier, :block)
        p = problem(comm, ir, precond); s = problem(MPI.COMM_SELF, Colon(), precond)
        err = 0.0
        for k in (:Rx, :Ry, :Rz, :z, :jx, :jy, :jz, :jt, :A, :g, :M)
            a = getproperty(p, k); b = getproperty(s, k)[:, :, ir]
            err = max(err, maximum(abs, a .- b) / max(maximum(abs, getproperty(s, k)), 1e-300))
        end
        err = gmaxv(err); eΦ = abs(p.Φ - s.Φ) / s.Φ
        me == 0 && @printf("  n=%d %-8s: max rel diff vs 1 rank %.3e (arrays), Φ %.3e, neighbour heights outside %s (1 rank %s)\n",
                           R, precond, err, eΦ, string(p.nout), string(s.nout))
        @test err <= 1e-12 && eΦ <= 1e-12 && p.nout == s.nout
    end
    # a short solve on the smoothed fixture (horizontal variations of T and B × 0.1, as test_nocut_operators.jl; on the
    # fixture itself the steps are large and the rounding of the global sums changes the path): the same steps on R ranks
    lm = sum(fall.lnT; dims = (2, 3)) ./ (ny * NX)
    function solve(c, sl)
        par = H.slab_par(c, NX, ny, nt)
        lT = (lm .+ 0.1 .* (fall.lnT .- lm))[:, :, sl]; Bx = 0.1 .* fall.Bx[:, :, sl]; By = 0.1 .* fall.By[:, :, sl]; Bz = 0.1 .* fall.Bz[:, :, sl]
        lnP, z0, _ = PT.column_hse_tau(par, fall.lt, lT, Bx, By, Bz, tab, g)
        PT.solve_tau(par, tab, g, fall.lt, lT, Bx, By, Bz, lnP, z0, dx, dy; logtau_cut = NOCUT, prm..., height_reference = :auto,
                     reliability = :logistic, reliability_logtau_c = -4.0, reliability_min = 1e-3, stop = :gn, max_steps = 2,
                     step_control = :trust)
    end
    a = solve(comm, ir); b = solve(MPI.COMM_SELF, Colon())
    eu = gmaxv(maximum(abs, a[1] .- b[1][:, :, ir])); ez = gmaxv(maximum(abs, a[2] .- b[2][:, :, ir]))
    me == 0 && @printf("  n=%d solve (2 steps): max |Δ ln P| %.3e, max |Δz| %.3e m, steps %d / %d\n", R, eu, ez, a[5], b[5])
    @test a[5] == b[5] && eu <= 1e-8 && ez <= 1e-2
end
# a failed @testset throws above (non-zero exit on that rank, which ends the mpiexec job)
MPI.Barrier(comm)
MPI.Finalize()

# Multi-rank checks of the equilibrium adjoint; run with `mpiexec -n R julia --project -t 2 test/mpi/mpi_adjoint.jl`
# (R = 2, 3). Every case of adjoint_cases() passes its dot-product check on R ranks, and its adjoint pairing equals the
# one computed by rank 0 alone (COMM_SELF, the whole domain) to round-off of the global sums.
using Test
using HSEMHS
using MPI
using HDF5
using LinearAlgebra
using Statistics

const H = HSEMHS
BLAS.set_num_threads(1)
H.ensure_mpi()
include(joinpath(@__DIR__, "..", "adjoint_helpers.jl"))

const comm = MPI.COMM_WORLD
const me = MPI.Comm_rank(comm)

@testset "equilibrium adjoint on $(MPI.Comm_size(comm)) ranks" begin
    tab = H.load_table(ETABLE)
    for case in filter(c -> occursin(Regex(get(ENV, "ADJ_CASES", ".*")), c.name), adjoint_cases())
        inp = adjoint_inputs(case.grid)
        r = adjoint_dot_error(comm, case, inp, tab)
        me == 0 && @info "adjoint check" case = case.name ranks = MPI.Comm_size(comm) err = r.err
        @test r.err < case.tol
        one = me == 0 ? adjoint_dot_error(MPI.COMM_SELF, case, inp, tab; hs = (1e-5,)) : nothing
        rhs1 = MPI.bcast(me == 0 ? one.rhs : 0.0, 0, comm)
        tolr = H.poisson_mode(case.mode) ? 1e-6 : 1e-10                  # Poisson: iterative solves on other rank counts
        @test abs(r.rhs - rhs1) <= tolr * abs(rhs1)
    end
    # A B direction on rank 0 alone (a perturbation inside its slab): the other ranks pass none and take zeros, every
    # rank runs the same collectives, and the tangent is that of explicit zeros on them
    for case in filter(c -> c.mode in (:mhs_poisson_ltau, :mhs_poisson_z), adjoint_cases())
        inp = adjoint_inputs(case.grid); nk, NY, NX = size(inp.lnT)
        ws = adjoint_workspace(comm, case, inp, tab); ir = H.owned_columns(ws)
        lnT = off_breaks(inp.lnT[:, :, ir], tab)
        H.solve_embedded!(ws, lnT, inp.Bx[:, :, ir], inp.By[:, :, ir], inp.Bz[:, :, ir]; record = true)
        dT = zeros(size(lnT)); b = 1e-3 .* ones(size(lnT))
        Bk = me == 0 ? (Bx = b, By = b, Bz = b) : NamedTuple()
        t1 = H.tangent_embedded!(ws, dT; Bk...)
        z0 = zeros(size(lnT)); t2 = H.tangent_embedded!(ws, dT; Bx = me == 0 ? b : z0, By = me == 0 ? b : z0, Bz = me == 0 ? b : z0)
        @test all(getfield(t1, nm) == getfield(t2, nm) for nm in H.COTANGENT_FIELDS)
        me == 0 && @info "B direction on one rank" case = case.name
        H.free_embedded!(ws)
    end
end

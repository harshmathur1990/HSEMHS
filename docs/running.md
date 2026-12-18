# Running

## Command line

Every mode runs through one script, from the `HSEMHS/` directory:

```sh
julia --project=. -t 32 scripts/run.jl config.toml                                       # threads only
~/.julia/bin/mpiexecjl --project=. -n 8 julia --project=. -t 8 scripts/run.jl config.toml   # 8 MPI ranks × 8 threads
```

`-n` is the number of MPI ranks and `-t` the number of Julia threads **per rank**. Keep ranks × threads at or below the
number of cores on each node.

| Mode | How the work is split |
|---|---|
| `column-hse-z` | 2-D blocks of columns (`[parallel] px, py`, 0 = automatic) |
| τ, mass and `mhs-poisson-z` modes | slabs in x (each rank needs at least two x columns); every rank threads over all its columns |
| `full-mhs-z` | 2-D blocks chosen by the driver |

Columns are never split between ranks.

### Ranks, threads and memory domains

On a node with several memory (NUMA) domains, run **one rank per domain** with its threads on that domain's cores. On a
64-core AMD Zen 3 node with eight domains, 8 ranks × 8 threads ran `mhs-poisson-ltau` on 252² columns in 67 s, against
631 s with 1 rank × 64 threads. `test/scripts/numa_bind.sh` pins rank r of a node to domain r mod `NUMA_PER_NODE`:

```sh
~/.julia/bin/mpiexecjl --project=. -n 8 test/scripts/numa_bind.sh julia --project=. -t 8 scripts/run.jl config.toml
```

BLAS runs on one thread (set by `scripts/run.jl`); `mhs-poisson-ltau` raises it during its solve.

### Across nodes

MPI.jl's bundled MPICH has no InfiniBand support and runs over TCP, which gives no gain across nodes. For multi-node runs
configure MPI.jl for a system MPI built with InfiniBand (UCX) and launch with that MPI's `mpiexec`:

```sh
julia --project=. -e 'using MPIPreferences; MPIPreferences.use_system_binary()'   # with the system MPI on PATH
```

The Gauss–Newton steps of the Poisson modes do not scale beyond about two nodes,
so one node is usually the best choice for maps up to a few hundred pixels across.

## The log

The log goes to standard output, one line per event, prefixed by the elapsed time. A `mhs-poisson-ltau` run:

```text
[    9.3s] mhs-poisson-ltau: input ../IO/tau252/input_eos_mu1.0.nc: 95 levels log10 τ500 -8.00 … 1.40, 252 × 252 columns, dx 95.24 km, g 274.00; ranks 8 (x slabs), threads 8
[    9.8s] mhs-poisson-ltau: output: cooperative HDF5 (output.parallel_hdf5 = false)
[   33.7s] mhs-poisson-ltau: start: cut at log10 τ = -4.00 (level 41, 54 ln P levels + 1 height per column), Φ 1.790835e+10, RMS 2.8427e-06 | log τ [-9, -3): horiz 0.219, vert 0.463; ... | z(τ=1) p1/p50/p99 -577.2 / -410.8 / -284.3 km
[   40.1s] mhs-poisson-ltau: step  1: Φ/Φ₀ 6.433e-02 (ΔΦ/Φ 9.36e-01, predicted 9.86e-01, model 9.86e-01, ρ 0.95), RMS 7.2098e-07 | CG 26 its ... | z(τ=1) p1/p50/p99 -143.0 / -97.7 / -63.5 km | 5.6 s
...
[   55.6s] mhs-poisson-ltau: step  7: Φ/Φ₀ 5.037e-03 (ΔΦ/Φ 2.56e-07, predicted 2.53e-07, ...), max|δc| 0.3 km | ...
[   56.8s] mhs-poisson-ltau: stop check (step 7): qualified, regularised decrement in [8.65e-10, 1.74e-07] (tol 1e-03) | ...
[   56.8s] mhs-poisson-ltau: converged: decrement < 1e-03 qualified (last max|δc| 348.9 m)
[   56.8s] mhs-poisson-ltau: end: log τ [-9, -3): horiz 0.051, vert 0.023; log τ [-3, -2): horiz 0.015, vert 0.026; ...
[   57.0s] mhs-poisson-ltau: solve done in 7 steps, Φ/Φ₀ 5.037e-03; gauge shift -29.1 km
[   64.1s] mhs-poisson-ltau: z(τ=1) p1/p50/p99 -18.8 / -1.5 / 26.4 km; wrote out/hse3d_B0_2026-12-10/cutp_m0.3.h5
```

| Line | What it tells you |
|---|---|
| `input` | The grid that was read, the spacing and g. Check these first. |
| `output` | How the output will be written (cooperative or parallel HDF5) and why. |
| `start` | The column-HSE start: where the cut is, the objective Φ, and the force imbalance per band of log τ in units of ρg (`horiz`, `vert`). |
| `step n` | Φ relative to the start, actual against predicted decrease (`ρ` near 1 is good), conjugate-gradient iterations, largest height change of a column, the spread of z(τ = 1). |
| `stop check` | The confirmation of the stop at the returned state: `qualified`, `rejected` or `undecided`. |
| `converged` / `max_iter` / … | How the solve ended ([below](#how-a-solve-stops)). |
| `end` | The force imbalance per band after the solve. Compare with `start`. |
| `wrote` | The output file and the distribution of z(τ = 1). |

## How a solve stops

| Mode | Stopping rule | Limit |
|---|---|---|
| `column-hse-*` | none: a direct integration | — |
| `mhs-poisson-ltau`, `-logm` | `stop = "gn"`: the predicted relative decrease of a Gauss–Newton step is below `gn_tol` (10⁻³) on `gn_consec` (2) steps, and a check at the returned state confirms it (`qualified`) | `max_steps` (25) |
| `mhs-poisson-z` | ΔΦ/Φ < `rtol` (10⁻⁴) on `n_consec` (3) consecutive steps | `max_steps` (100) |
| `full-mhs-z` | \|ΔΦ\|/Φ < `phi_rtol` (10⁻⁶) on 3 accepted steps | wall time; a file named `STOP` in the run directory |

The reason is in the log and in the output attribute `stop_reason`:

| `stop_reason` | Meaning |
|---|---|
| `converged` | The stopping rule was met (and qualified, for `stop = "gn"`). |
| `max_iter` | The step limit was reached. The atmosphere is valid but **not converged**. |
| `no_descent` | No damping gave a decrease of Φ. |
| `domain_limited` | The step was limited by the edge of the EOS table. |
| `unresolved` | The stop check could not decide within its budget (`qual_maxit`). |

A met stopping rule does not certify small force residuals: check the `end` line of the log.

## Exit codes

| Code | Meaning | Output |
|---|---|---|
| 0 | converged | written |
| 2 | valid but not converged (`max_iter`, stalled) | written |
| 3 | invalid result: EOS failure, non-finite, non-positive or folded fields | **not written**; a record `<output>.failed.txt` is written beside it |
| 4 | invalid input or configuration | not written |

An invalid run never deletes or replaces an existing file at `run.output`. In a script, accept 2 explicitly if you want to
keep unconverged results:

```sh
julia --project=. -t 32 scripts/run.jl run.toml; rc=$?
case $rc in
  0) echo "converged" ;;
  2) echo "valid, not converged: see the status attributes of the output" ;;
  *) echo "failed ($rc)"; exit $rc ;;
esac
```

`full-mhs-z` returns 0 when its driver finishes; read its status from the log (`solver returned: …`).

## Reproducibility

Global sums are reduced across ranks in an order that depends on the rank count, and BLAS results depend on the CPU, so
results agree between layouts and machines to rounding, not bitwise. A converged solve is insensitive to this; a run
stopped by its step limit can differ by tens of metres in z.

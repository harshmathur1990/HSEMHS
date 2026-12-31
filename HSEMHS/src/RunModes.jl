# Drivers of run.mode = "column-hse-ltau", "column-hse-logm", "mhs-poisson-z", "mhs-poisson-ltau" and "mhs-poisson-logm" (MPI slabs in x + threads; Slab.jl).
# "column-hse-z" is run_column_hse (RunColumnHSE.jl); "full-mhs-z" runs through scripts/run.jl (M5 driver).

using .Slab
import .PoissonZ, .PoissonTau

zyx_of(f::Field, b) = [f[i, j, k] for k in 1:b.nz, j in 1:b.ny, i in 1:b.nx]
xyz_of(A::AbstractArray{<:Real,3}) = permutedims(A, (3, 2, 1))

"""physics.g for a τ-grid input (no file attributes in the IO/input-mhs-ltau.nc layout)."""
function tau_gravity(cfg, path)
    v = cfg.physics.g
    v isa Real && return Float64(v)
    a = h5open(f -> attrs_dict(f), path)
    haskey(a, "gravity_m_s2") && return Float64(a["gravity_m_s2"])
    invalid("physics.g = \"from_input\" but $path has no gravity_m_s2 attribute; set physics.g (e.g. 274.0)")
end
attrs_dict(f) = Dict(k => read(attributes(f)[k]) for k in keys(attributes(f)))

"""
τ-grid or column-mass input through the embedded API: coordinates from the file, the slab workspace from `prepare_embedded` on
COMM_WORLD (so the file drivers run exactly the embedded numerics), then this rank's slab of T and B.
"""
function tau_setup(cfg, tag, mode::Symbol)
    t0 = time()
    path = cfg.input.file
    isfile(path) || invalid("input file $path does not exist")
    ensure_mpi()
    NX, NY, nt = PoissonTau.tau_input_size(path)
    mass = mass_mode(mode); axname = mass ? "log10 m" : "log10 τ500"
    lt, x, y = h5open(f -> tau_coords(f, path, cfg.input.x, cfg.input.y; mass = mass), path)
    dx, dy = x[2] - x[1], y[2] - y[1]
    (dx > 0 && dy > 0) || invalid("$path: x and y must increase")
    issorted(lt) || invalid("$axname must increase (top level first) in $path")
    g = tau_gravity(cfg, path)
    tab = load_eos(cfg)
    G = cfg.tau_grid; P = cfg.poisson
    column = ColumnTauOptions(align = G.align)
    gn = !gn_mode(mode) ? nothing :
              PoissonTauOptions(logtau_cut = mass ? P.logm_cut : P.logtau_cut, cut_frame = Symbol(P.cut_frame), max_steps = P.max_steps == 0 ? 25 : P.max_steps, rtol = P.rtol,
                                n_consec = P.n_consec, stop = Symbol(P.stop), gn_tol = P.gn_tol, gn_consec = P.gn_consec,
                                cg_tol = P.cg_tol, cg_maxit = P.cg_maxit, dc_cap_m = P.dc_cap_m, lm_mu0 = P.lm_mu0,
                                lm = Symbol(P.lm), forcing = Symbol(P.forcing), cg_cap = P.cg_cap, eta_min = P.eta_min,
                                eta_max = P.eta_max, precond = Symbol(P.precond), klow = P.klow, damping = Symbol(P.damping),
                                qual_maxit = P.qual_maxit, horiz_weight = P.horiz_weight,
                                lnp_bound = P.lnp_bound, cut_dlnp = P.cut_dlnp, balance_model = Symbol(P.balance_model),
                                suppress_beta_star = P.suppress_beta_star, aniso_beta_star = P.aniso_beta_star, aniso_p = P.aniso_p, aniso_eps = P.aniso_eps,
                                beta_update = Symbol(P.beta_update),
                                height_reference = Symbol(P.height_reference), reliability = Symbol(P.reliability),
                                reliability_logtau_c = P.reliability_logtau_c, reliability_p = P.reliability_p,
                                reliability_min = P.reliability_min, vertical_quadrature = Symbol(P.vertical_quadrature),
                                horizontal_derivative = Symbol(P.horizontal_derivative), step_control = Symbol(P.step_control))
    poisson = mass && gn !== nothing ? PoissonMassOptions(gn) : gn
    logm0(s) = MPI.Comm_rank(MPI.COMM_WORLD) == 0 && (println(@sprintf("[%7.1fs] %s: %s", time() - t0, tag, s)); flush(stdout))
    vw = config_view(cfg)
    cfg.tau.mu == 1.0 || invalid("tau.mu applies to the height modes only; τ modes take view.mu")
    ws = prepare_embedded(MPI.COMM_WORLD, mode; axis = lt, x = x, y = y, eos = tab, g = g, column = column,
                          poisson = poisson, logf = logm0, view = vw)
    par = ws.par
    logm(s) = rprint(par, @sprintf("[%7.1fs] %s: %s", time() - t0, tag, s))
    _, _, _, T, Bx, By, Bz = PoissonTau.read_tau_input(par, path; xname = cfg.input.x, yname = cfg.input.y, mu = vw.mu,
                                                       azimuth_deg = vw.azimuth_deg)
    frame = h5open(f -> haskey(f, "B_los") ? :los : :local, path)            # read_tau_input has checked the field datasets
    logm(@sprintf("input %s: %d levels %s %.2f … %.2f, %d × %d columns, dx %.2f km, g %.2f; ranks %d (x slabs), threads %d",
                  path, nt, axname, lt[1], lt[end], NX, NY, dx / 1e3, g, par.nranks, Threads.nthreads()))
    vw.mu == 1.0 || logm(@sprintf("view: μ %.4f (θ %.2f°), azimuth %.1f°, geometry %s; %s is along the line of sight",
                                    vw.mu, acosd(vw.mu), vw.azimuth_deg, vw.geometry, mass ? "m" : "τ"))
    frame == :los && logm(@sprintf("field: B_los, B_perp, B_azimuth (observer's frame) rotated to the local frame of μ %.4f, azimuth %.1f°",
                                   vw.mu, vw.azimuth_deg))
    io, io_why = hdf5_io(par, cfg.output, cfg.run.output)
    logm(hdf5_io_line(io, io_why))
    return (; ws, par, logm, mass, lt, x, y, T, Bx, By, Bz, dx, dy, g, tab, t0, path, table_file = eos_table_path(cfg), view = vw, io,
            field_frame = frame)
end

"""
`[poisson] start_file`: this rank's slab of ln Pgas and z_m from an earlier output of the τ (mass) modes, the start
state of the solve (`solve_embedded!(...; start = :given)`). The file must have the run's axis (to 1e-9), x and y
coordinates and view; its T is only compared (logged). The path is taken as given, like input.file.
"""
function read_start_file(s, path)
    isfile(path) || invalid("poisson start_file $path does not exist")
    grp = s.mass ? "mass_grid" : "tau_grid"; axn = s.mass ? "log10m" : "logtau500"; ir = owned_x(s.par)
    h5open(path, "r") do f
        for nm in ("$grp/$axn", "$grp/Pgas", "$grp/z_m", "$grp/T", "coords/x_m", "coords/y_m")
            haskey(f, nm) || invalid("poisson start_file $path has no dataset /$nm (an output of $(s.mass ? "the logm" : "the ltau") modes)")
        end
        ax = Float64.(read(f["$grp/$axn"])); x = Float64.(read(f["coords/x_m"])); y = Float64.(read(f["coords/y_m"]))
        length(ax) == length(s.lt) && maximum(abs, ax .- s.lt) <= 1e-9 ||
            invalid("poisson start_file $path: its $axn axis ($(length(ax)) levels, $(ax[1]) … $(ax[end])) is not the run's " *
                    "($(length(s.lt)) levels, $(s.lt[1]) … $(s.lt[end]))")
        same(a, b) = length(a) == length(b) && maximum(abs, a .- b) <= 1e-6 * max(abs(b[2] - b[1]), 1.0)   # [m]
        same(x, s.x) && same(y, s.y) ||
            invalid("poisson start_file $path: its x, y ($(length(x)) × $(length(y))) are not the run's ($(length(s.x)) × $(length(s.y)))")
        a = attrs_dict(f)
        for (k, v) in view_attrs(s.view)                   # the τ (m) axis is along the line of sight of the view
            haskey(a, k) || continue
            (v isa Real ? abs(a[k] - v) <= 1e-9 : a[k] == v) || invalid("poisson start_file $path has $k = $(a[k]); the run has $v")
        end
        rz(nm) = permutedims(Float64.(f["$grp/$nm"][ir, :, :]), (3, 2, 1))   # Julia (x, y, τ) on file
        lnP = log.(rz("Pgas")); z = rz("z_m")
        dT = gmax(s.par, maximum(abs, log.(rz("T")) .- log.(s.T)))
        return (lnP = lnP, z = z), dT
    end
end

# ---- checkpoint, stop file and resume of mhs-poisson-ltau, -logm (PoissonTau.solve_tau `checkpoint`, `resume`) ----
"""The checkpoint of output `out`: `<output stem>.ckpt.h5` (stem: `out` without its extension)."""
checkpoint_path(out) = splitext(out)[1] * ".ckpt.h5"
"""The stop file of output `out`: `<output>.stop`."""
stop_path(out) = out * ".stop"
"""[poisson] settings that define Φ: a resume refuses a checkpoint made with other values (the rest only changes the
solver path and is logged when it differs)."""
const CKPT_OBJECTIVE = (:logtau_cut, :cut_frame, :balance_model, :suppress_beta_star, :aniso_beta_star, :aniso_p, :aniso_eps,
                        :beta_update, :height_reference, :horiz_weight, :cut_dlnp, :lnp_bound, :polish, :reliability,
                        :reliability_logtau_c, :reliability_p, :reliability_min, :vertical_quadrature, :horizontal_derivative)
"""[poisson] settings added after the checkpoint format: a checkpoint without their ckpt_opt_* was made with the default."""
const CKPT_ADDED = (:reliability, :reliability_logtau_c, :reliability_p, :reliability_min, :vertical_quadrature, :horizontal_derivative,
                    :step_control)
ckpt_attr(v) = v isa Symbol ? String(v) : v
const CKPT_DATA = ("lnP", "c", "zrel", "wc", "wf", "ereg", "H", "dz")

"""
Checkpoint of the solver state `d` (`PoissonTau.solve_tau` `checkpoint`): the output of the mode at that state (gauged
as the final output, so a valid start_file), plus /checkpoint: `lnP` (ln P of every level, not rounded through Pgas),
`c` (slot-1 heights, not gauged), `zrel` (heights above the cut relative to it), the weights `wc`, `wf`, `ereg`, the layer
scales `H`, `dz` and for the face models `sf`, `bfx`, `bfy`, `bfz`, `beta` (β₀ with beta_update = consistent), with the
reliability `rel` (R_f) and `rel_par` (log10 τ_c, p, R_min); attributes
ckpt_* (step state, cut level, height reference level, grid, every [poisson] setting as ckpt_opt_*), config_hash,
wall_time. Written to `path`.tmp, then renamed (rank 0) over `path`: the file at `path` is always a whole checkpoint.
"""
function write_checkpoint(s, cfg, path, d)
    t = time(); par = s.par; lt = s.lt; w = d.weights; o = s.ws.poisson
    z = copy(d.z)
    logtau = s.mass ? PoissonTau.logtau_mass(log.(s.T), d.u, lt, s.tab) : nothing
    PoissonTau.gauge!(par, z, lt, logtau)
    zt1m = s.mass ? [PoissonTau.interp_lt(@view(z[:, j, i]), @view(logtau[:, j, i]), 0.0) for j in 1:size(z, 2), i in 1:size(z, 3)] : nothing
    slabs = Pair{String,Any}["checkpoint/lnP" => xyz_of(d.u), "checkpoint/c" => permutedims(d.c, (2, 1)), "checkpoint/zrel" => xyz_of(d.zrel)]
    for k in (:sf, :bfx, :bfy, :bfz, :beta)
        hasproperty(w, k) && push!(slabs, "checkpoint/$k" => xyz_of(getproperty(w, k)))
    end
    small = Pair{String,Any}["checkpoint/$k" => getproperty(w, k) for k in (:wc, :wf, :ereg, :H, :dz, :rel, :rel_par) if hasproperty(w, k)]
    a = Dict{String,Any}("mode" => cfg.run.mode, (s.mass ? "logm_cut" : "logtau_cut") => lt[w.kc],
                         (s.mass ? "logm_cut_frame" : "logtau_cut_frame") => String(o.cut_frame), "phi_start" => d.phi0,
                         "phi_end" => d.phi, "steps" => d.step, "align" => cfg.tau_grid.align, "stop_reason" => String(d.reason),
                         "status" => "checkpoint", "solve_seconds" => d.seconds, "ranks" => par.nranks, "threads" => Threads.nthreads(),
                         "ckpt_step" => d.step, "ckpt_phi" => d.phi, "ckpt_phi0" => d.phi0, "ckpt_lm_mu" => d.lm_mu,
                         "ckpt_nsmall" => d.nsmall, "ckpt_npred" => d.npred, "ckpt_cg_tol" => d.cg_tol, "ckpt_switch_step" => d.switch_step,
                         "ckpt_kc" => w.kc, "ckpt_n1" => w.n1, "ckpt_NX" => w.NX, "ckpt_ny" => w.ny, "ckpt_kref" => d.kref,
                         "ckpt_beta_update" => String(get(w, :beta_update, :frozen)), "ckpt_reason" => String(d.reason),
                         "config_hash" => config_hash(cfg), "wall_time" => string(Dates.now()))
    for k in fieldnames(typeof(o)); a["ckpt_opt_$k"] = ckpt_attr(getfield(o, k)); end
    tmp = path * ".tmp"
    write_tau_grid(s, tmp, lt, z, d.u, a; logtau = logtau, zt1m = zt1m, extra = slabs, extra_small = small, quiet = true)
    rank0(par) && mv(tmp, path; force = true)
    par.nranks > 1 && MPI.Barrier(par.comm)
    s.logm(@sprintf("checkpoint after step %d (%s): %s in %.1f s", d.step, d.reason, path, time() - t))
    return nothing
end

"""
`[poisson] resume = true`: the start state and the solver state of the checkpoint `path` (`write_checkpoint`) for
`solve_embedded!(...; start = :given, start_state, resume)`: ln P exactly as checkpointed, its weights, layer scales,
face data, heights c and zrel, μ and step state. Refused (InvalidInput) unless it is a checkpoint of this mode with the
same axis, x, y, view (`read_start_file`), T, B, EOS table, g and objective settings (`CKPT_OBJECTIVE`) and carries the
objective data of its balance model; other [poisson] settings that differ are logged (they change the solver path, not Φ).
"""
function read_checkpoint(s, cfg, path)
    given, dT = read_start_file(s, path)
    grp = s.mass ? "mass_grid" : "tau_grid"; ir = owned_x(s.par); o = s.ws.poisson
    h5open(path, "r") do f
        why = "poisson resume: $path"
        haskey(f, "checkpoint") || invalid("$why has no /checkpoint group (not a checkpoint; as start_file without resume it starts a new solve)")
        a = attrs_dict(f)
        get(a, "mode", "") == cfg.run.mode || invalid("$why is a checkpoint of mode $(get(a, "mode", "?")), this run is $(cfg.run.mode)")
        for k in fieldnames(typeof(o))
            v = ckpt_attr(getfield(o, k)); key = "ckpt_opt_$k"
            haskey(a, key) || k in CKPT_ADDED || invalid("$why has no attribute $key (not a checkpoint of this version)")
            haskey(a, key) || (a[key] = ckpt_attr(getfield(typeof(o)(), k)))   # an earlier checkpoint: the default
            isequal(a[key], v) && continue
            k in CKPT_OBJECTIVE && invalid("$why was made with poisson.$k = $(a[key]); this run has $v (another objective)")
            k == :max_steps || s.logm("resume: poisson.$k = $v here, $(a[key]) in the checkpoint (solver path only: not the original steps)")
        end
        abspath(eos_table_path(cfg)) == get(a, "eos_table", "") || invalid("$why was made with the EOS table $(get(a, "eos_table", "?"))")
        isequal(Float64(a["g"]), s.g) || invalid("$why was made with g = $(a["g"]); this run has $(s.g)")
        rz(nm) = permutedims(Float64.(f[nm][ir, :, :]), (3, 2, 1))
        nB = sum(count(rz("$grp/$c") .!= B) for (c, B) in (("Bx", s.Bx), ("By", s.By), ("Bz", s.Bz)))
        dT == 0 && gcount(s.par, nB) == 0 || invalid("$why: its T or B differ from the input's (max |Δ ln T| $dT)")
        fu = o.balance_model != :legacy; mm = o.balance_model in (:suppressed, :anisotropic)
        need = vcat(collect(CKPT_DATA), fu ? ["sf"] : String[], mm ? ["bfx", "bfy", "bfz", "beta"] : String[])
        for nm in need
            haskey(f, "checkpoint/$nm") || invalid("$why has no objective data /checkpoint/$nm (needed by balance_model = $(o.balance_model))")
        end
        w = (wc = read(f["checkpoint/wc"]), wf = read(f["checkpoint/wf"]), ereg = read(f["checkpoint/ereg"]), kc = a["ckpt_kc"],
             n1 = a["ckpt_n1"], NX = a["ckpt_NX"], ny = a["ckpt_ny"], H = read(f["checkpoint/H"]), dz = read(f["checkpoint/dz"]))
        fu && (w = merge(w, (sf = rz("checkpoint/sf"),)))
        mm && (w = merge(w, (bfx = rz("checkpoint/bfx"), bfy = rz("checkpoint/bfy"), bfz = rz("checkpoint/bfz"), beta = rz("checkpoint/beta"))))
        a["ckpt_beta_update"] == "consistent" && (w = merge(w, (beta_update = :consistent,)))
        o.reliability == :logistic && !haskey(f, "checkpoint/rel") && invalid("$why has no objective data /checkpoint/rel (needed by reliability = logistic)")
        haskey(f, "checkpoint/rel") && (w = merge(w, (rel = read(f["checkpoint/rel"]), rel_par = read(f["checkpoint/rel_par"]))))
        rs = (step = a["ckpt_step"], phi = a["ckpt_phi"], phi0 = a["ckpt_phi0"], lm_mu = a["ckpt_lm_mu"], nsmall = a["ckpt_nsmall"],
              npred = a["ckpt_npred"], cg_tol = a["ckpt_cg_tol"], switch_step = a["ckpt_switch_step"], kref = a["ckpt_kref"],
              c = permutedims(Float64.(f["checkpoint/c"][ir, :]), (2, 1)), zrel = rz("checkpoint/zrel"), weights = w)
        return (lnP = rz("checkpoint/lnP"), z = given.z), rs
    end
end

"""log10 τ500 (`mass`: log10 m [kg m⁻²]), x and y [m] of a τ-grid or column-mass input (`PoissonTau.read_tau_input`)."""
function tau_coords(f, path, xname, yname; mass = false)
    mass ? haskey(f, "log10m") || invalid("$path has no dataset \"log10m\", which the column-mass (logm) modes read") :
           haskey(f, "log10tau500") || haskey(f, "logtau500") ||
           invalid("$path has no log10 τ500 axis" * (haskey(f, "log10m") ? " (it has log10m: use a logm mode)" : ""))
    if mass || haskey(f, "log10tau500")
        for nm in (xname, yname)
            haskey(f, nm) || invalid("$path has no dataset \"$nm\" (τ-grid inputs carry x and y like the height-grid input)")
        end
        ax(nm) = (a = attributes(f[nm]); fac = haskey(a, "units") ? UNIT_FACTORS[:length][attr_string(read(a["units"]))] : 1.0;
                  Float64.(read(f[nm])) .* fac)
        return mass ? PoissonTau.read_log10m(f) : read(f["log10tau500"]), ax(xname), ax(yname)
    end
    return read(f["logtau500"]), Float64.(read(f["x_m"])), Float64.(read(f["y_m"]))
end

"""
Output of the τ and column-mass modes: /tau_grid (axis logtau500), or /mass_grid (axis log10m [kg m⁻²], with logtau500 a
field: `logtau`), and /coords. `zt1m` (ny, nx): z(τ = 1) of a mass axis, on which τ = 1 is not a level.
"""
function write_tau_grid(s, out, lt, z, lnP, attrs; logtau = nothing, zt1m = nothing, extra = Pair{String,Any}[],
                        extra_small = Pair{String,Any}[], quiet = false)
    grp = s.mass ? "mass_grid" : "tau_grid"
    rho = similar(lnP)
    Threads.@threads for idx in eachindex(lnP)
        r, _, _ = lnrho_dY(s.tab, log(s.T[idx]), lnP[idx]); rho[idx] = exp(r)
    end
    zt1 = s.mass ? permutedims(zt1m, (2, 1)) :
          [PoissonTau.interp_lt(@view(z[:, j, i]), lt, 0.0) for i in 1:size(z, 3), j in 1:size(z, 2)]   # (x, y)
    slabs = ["$grp/z_m" => xyz_of(z), "$grp/Pgas" => xyz_of(exp.(lnP)), "$grp/rho" => xyz_of(rho),
             "$grp/T" => xyz_of(s.T), "$grp/Bx" => xyz_of(s.Bx), "$grp/By" => xyz_of(s.By),
             "$grp/Bz" => xyz_of(s.Bz), "$grp/z_tau1_m" => zt1]
    s.mass && push!(slabs, "$grp/logtau500" => xyz_of(logtau))
    if s.field_frame == :los                               # the field also in the frame it was given in
        lo, pe, ch = local_to_los(s.Bx, s.By, s.Bz, s.view.mu, s.view.azimuth_deg)
        push!(slabs, "$grp/B_los" => xyz_of(lo), "$grp/B_perp" => xyz_of(pe), "$grp/B_azimuth_deg" => xyz_of(rad2deg.(ch)))
    end
    small = ["$grp/$(s.mass ? "log10m" : "logtau500")" => lt, "coords/x_m" => s.x, "coords/y_m" => s.y]
    append!(slabs, extra); small = vcat(small, extra_small)
    a = Dict{String,Any}("input" => abspath(s.path), "eos_table" => abspath(s.table_file), "eos_model" => eos_model(s.tab),
                         "g" => s.g, "field_input" => String(s.field_frame), "mpi_ranks" => s.par.nranks, "threads" => Threads.nthreads(), "hdf5_io" => String(s.io),
                         "units" => s.mass ? "SI: log10m of m in kg m-2, z m, Pgas Pa, rho kg m-3, T K, B T; arrays Julia (x, y, m), h5py (m, y, x)" :
                                    "SI: z m, Pgas Pa, rho kg m-3, T K, B T (B_azimuth_deg in degrees); arrays Julia (x, y, τ), h5py (τ, y, x)")
    merge!(a, attrs)
    merge!(a, view_attrs(s.view))
    coop_write(s.par, out, slabs, small, a; io = s.io)
    quiet && return nothing
    zq = gquantiles(s.par, s.mass ? zt1m : z[argmin(abs.(lt)), :, :], [0.01, 0.5, 0.99]) ./ 1e3
    s.logm(@sprintf("z(τ=1) p1/p50/p99 %.1f / %.1f / %.1f km; wrote %s", zq..., out))
end

function check_output(par, cfg)
    out = cfg.run.output
    ok = !isfile(out) || cfg.run.overwrite
    gcount(par, ok ? 0 : 1) == 0 || invalid("output $out exists (set run.overwrite = true)")
    rank0(par) && mkpath(dirname(abspath(out)))
    return out
end

"""
An invalid result (EOS failure, non-finite, non-positive, folded or collapsed fields): logged and not written; the driver returns
its status (exit 3). Every rank takes the same branch (the status is global). The output path is left as it was: a file
already there (an earlier run's, with run.overwrite = true) is not deleted, but the log says it was not replaced, and
rank 0 writes the failure record `<output>.failed.txt` (status, reason, messages, config, time) beside it. A later
valid run at that path removes the record (`clear_failure_record`).
"""
function invalid_result(logm, st, par, out, cfg)
    st.valid && return false
    old = gcount(par, rank0(par) && isfile(out) ? 1 : 0) > 0
    logm("invalid result ($(st.reason)): " * join(st.messages, "; ") * "; no output written" *
         (old ? "; the existing $out is from an earlier run and was NOT replaced" : ""))
    if rank0(par)
        open(failure_record(out), "w") do io
            println(io, "status = ", st.status, "\nreason = ", st.reason, "\nconfig = ", abspath(cfg.path),
                    "\ntime = ", Dates.now(), "\noutput_not_written = ", abspath(out),
                    "\nexisting_file_from_an_earlier_run = ", old)
            foreach(m -> println(io, "message = ", m), st.messages)
        end
    end
    return true
end

failure_record(out) = out * ".failed.txt"
"""Remove a failure record left at this output path by an earlier invalid run (rank 0, after a valid write)."""
clear_failure_record(par, out) = (rank0(par) && isfile(failure_record(out)) && rm(failure_record(out)); nothing)

"""run.mode = "column-hse-ltau", "column-hse-logm": hydrostatic columns in τ or m (P, z, ρ on the axis), aligned on P + B²/2μ₀."""
function run_column_hse_ltau(cfg::Config)
    status = invalid_input                              # until the solve has returned
    name = cfg.run.mode
    s = tau_setup(cfg, name, Symbol(replace(name, "-" => "_")))
    try
        out = check_output(s.par, cfg)
        G = cfg.tau_grid
        res = solve_embedded!(s.ws, log.(s.T), s.Bx, s.By, s.Bz)
        st = res.status; status = st.status
        invalid_result(s.logm, st, s.par, out, cfg) && return status
        s.logm(@sprintf("columns: aligned on P + B²/2μ₀ = %.4e Pa (%d columns extrapolated)",
                        st.stats["align_total_pressure_Pa"], st.stats["align_extrapolated_columns"]))
        write_tau_grid(s, out, s.lt, res.z, res.lnP, Dict{String,Any}("mode" => name, "align" => G.align);
                       logtau = res.logtau500, zt1m = res.z_tau1)
        clear_failure_record(s.par, out)
    finally
        free_embedded!(s.ws)
    end
    return status
end

"""run.mode = "mhs-poisson-ltau", "mhs-poisson-logm": column HSE in τ or m, then the direct Poisson solve on that grid."""
function run_mhs_poisson_ltau(cfg::Config)
    status = invalid_input                              # until the solve has returned
    name = cfg.run.mode
    s = tau_setup(cfg, name, Symbol(replace(name, "-" => "_")))
    try
        out = check_output(s.par, cfg)
        G = cfg.tau_grid; P = cfg.poisson
        BLAS.set_num_threads(min(32, Threads.nthreads()))   # standalone driver only (the embedded API leaves BLAS alone)
        given = nothing; rs = nothing
        P.checkpoint_every >= 0 || invalid("poisson.checkpoint_every must be ≥ 0 (0: no checkpoints)")
        P.resume && isempty(P.start_file) && invalid("poisson.resume = true needs start_file = the checkpoint to continue (<output stem>.ckpt.h5)")
        ck = checkpoint_path(out); stopf = stop_path(out)
        P.checkpoint_every > 0 && !cfg.run.overwrite && isfile(ck) && abspath(ck) != abspath(P.start_file) &&
            invalid("checkpoint $ck exists (resume from it: start_file = it, resume = true; or set run.overwrite = true)")
        if P.resume
            given, rs = read_checkpoint(s, cfg, P.start_file)
            s.logm(@sprintf("resume from the checkpoint %s after step %d (Φ/Φ₀ %.6e)", P.start_file, rs.step, rs.phi / rs.phi0))
        elseif !isempty(P.start_file)
            given, dT = read_start_file(s, P.start_file)
            s.logm(@sprintf("start from %s: cut pressure taken from the file (ln P on every level, heights at and above the cut); max |ln T_file − ln T_input| %.3e",
                            P.start_file, dT))
        end
        gcount(s.par, rank0(s.par) && isfile(stopf) ? 1 : 0) > 0 && s.logm("stop file $stopf exists: the solve stops after its first step")
        ckw = (every = P.checkpoint_every, stop = stopf, write = d -> write_checkpoint(s, cfg, ck, d))
        res = try
            solve_embedded!(s.ws, log.(s.T), s.Bx, s.By, s.Bz; start = given === nothing ? :column_hse : :given, start_state = given,
                            checkpoint = ckw, resume = rs)
        finally
            BLAS.set_num_threads(1)
        end
        st = res.status; status = st.status
        if st.reason == :user_stop                      # a requested stop: output and checkpoint written, exit 0
            rank0(s.par) && rm(stopf; force = true)
            s.logm("stopped by $stopf (removed); continue with start_file = \"$ck\", resume = true")
            st.valid && (status = converged)
        end
        invalid_result(s.logm, st, s.par, out, cfg) && return status
        s.logm(@sprintf("solve done in %d steps, Φ/Φ₀ %.3e; gauge shift %.1f km", st.steps, st.phi / st.phi0,
                        st.stats["gauge_shift_m"] / 1e3))
        write_tau_grid(s, out, s.lt, res.z, res.lnP, Dict{String,Any}("mode" => name,
                       (s.mass ? "logm_cut" : "logtau_cut") => s.lt[st.stats["cut_level"]],
                       (s.mass ? "logm_cut_frame" : "logtau_cut_frame") => String(s.ws.poisson.cut_frame),
                       "phi_start" => st.phi0, "phi_end" => st.phi,
                       "steps" => st.steps, "align" => G.align,
                       "stop_reason" => String(st.reason), "gn_decrement" => st.gn_decrement, "status" => string(st.status),
                       "gn_decrement_source" => st.stats["gn_decrement_source"],
                       "roundoff" => st.stats["roundoff"], "phi_floor" => st.stats["phi_floor"],
                       "qual_outcome" => haskey(st.stats, "stop_check") ? st.stats["stop_check"]["outcome"] : "none",
                       "qual_lower" => haskey(st.stats, "stop_check") ? st.stats["stop_check"]["lower"] : NaN,
                       "qual_upper" => haskey(st.stats, "stop_check") ? st.stats["stop_check"]["upper"] : NaN,
                       ("work_" * k => Float64(v) for (k, v) in st.stats["work"])...,
                       "solve_seconds" => st.seconds, "ranks" => s.par.nranks, "threads" => Threads.nthreads(),
                       "resumed_after_step" => rs === nothing ? 0 : rs.step);
                       logtau = res.logtau500, zt1m = res.z_tau1)
        clear_failure_record(s.par, out)
    finally
        free_embedded!(s.ws)
    end
    return status
end

"""run.mode = "mhs-poisson-z": column HSE on the height grid (as column-hse-z), then the Poisson step below z_cut."""
function run_mhs_poisson_z(cfg::Config)
    status = invalid_input                              # until the solve has returned
    t0 = time()
    I = cfg.input; P = cfg.poisson
    P.checkpoint_every == 0 && !P.resume || invalid("poisson.checkpoint_every and resume apply to mhs-poisson-ltau and -logm only")
    spec = open_input(I.file; crop_z_m = I.crop_z_m, tname = I.temperature, xname = I.x, yname = I.y, zname = I.z)
    NX, NY, NZ = length(spec.x), length(spec.y), length(spec.z)
    ensure_mpi()
    g = input_gravity(cfg.physics.g, spec)
    o, Psrc = hse_opts_from_config(cfg, spec, g)
    eos = load_eos(cfg)
    column = ColumnZOptions(anchor = o.anchor, P_ref = o.P_ref, z_ref = o.z_ref, n_sub = o.n_sub, adapt = o.adapt,
                            rk_tol = o.rk_tol, n_sub_max = o.n_sub_max, tau_top = o.tau_top, H_max = o.H_max, mu = o.mu)
    poisson = PoissonZOptions(z_cut_m = P.z_cut_m, max_steps = P.max_steps == 0 ? 100 : P.max_steps, rtol = P.rtol, n_consec = P.n_consec,
                              anchor_w = P.anchor_w, cg_tol = P.cg_tol, cg_maxit = P.cg_maxit)
    logm0(s) = MPI.Comm_rank(MPI.COMM_WORLD) == 0 && (println(@sprintf("[%7.1fs] mhs-poisson-z: %s", time() - t0, s)); flush(stdout))
    vw = config_view(cfg)
    ws = prepare_embedded(MPI.COMM_WORLD, :mhs_poisson_z; axis = spec.z, x = spec.x, y = spec.y, eos = eos, g = g,
                          column = column, poisson = poisson, logf = logm0, view = vw)
    par = ws.par; b = par.block
    logm(s) = rprint(par, @sprintf("[%7.1fs] mhs-poisson-z: %s", time() - t0, s))
    try
        out = check_output(par, cfg)
        logm(@sprintf("grid %d×%d×%d, z_cut %.3f Mm, anchor %s P_ref = %.6g Pa (%s), g = %.3f, ranks %d (x slabs), threads %d",
                      NX, NY, NZ, P.z_cut_m / 1e6, o.anchor, o.P_ref, Psrc, g, par.nranks, Threads.nthreads()))
        io, io_why = hdf5_io(par, cfg.output, out)
        logm(hdf5_io_line(io, io_why))
        Tf = read_field(spec, par, I.temperature, :temperature; positive = true)
        T = zyx_of(Tf, b)
        Bx, By, Bz = (zyx_of(read_field(spec, par, nm, :field), b) for nm in (I.bx, I.by, I.bz))
        res = solve_embedded!(ws, log.(T), Bx, By, Bz)
        st = res.status; status = st.status
        invalid_result(logm, st, par, out, cfg) && return status
        logm("column HSE: " * join(["$k = $v" for (k, v) in sort(collect(st.stats); by = first)], ", "))
        z = spec.z
        zt1 = res.z_tau1
        zq = gquantiles(par, zt1, [0.01, 0.5, 0.99]) ./ 1e3
        kc = st.stats["cut_level"]
        dq = gquantiles(par, res.lnP[kc:end, :, :] .- log.(res.Pgas_start[kc:end, :, :]), [0.01, 0.5, 0.99])
        logm(@sprintf("done: ln(P/P_colhse) below z_cut p1/p50/p99 %.3f / %.3f / %.3f; z(τ=1) p1/p50/p99 %.1f / %.1f / %.1f km", dq..., zq...))
        slabs = ["atmosphere/Pgas" => xyz_of(res.Pgas), "atmosphere/rho" => xyz_of(res.rho), "atmosphere/T" => xyz_of(T),
                 "atmosphere/tau500" => xyz_of(res.tau500), "atmosphere/Bx_centre" => xyz_of(Bx), "atmosphere/By_centre" => xyz_of(By),
                 "atmosphere/Bz_centre" => xyz_of(Bz), "atmosphere/Pgas_column_hse" => xyz_of(res.Pgas_start),
                 "atmosphere/z_tau1_m" => permutedims(zt1, (2, 1))]
        small = ["coords/x_m" => spec.x, "coords/y_m" => spec.y, "coords/z_m" => z]
        a = Dict{String,Any}("kind" => "poisson_step", "mode" => "mhs-poisson-z", "accepted" => 0, "input" => abspath(I.file),
                             "z_cut_m" => P.z_cut_m, "eos_table" => abspath(eos_table_path(cfg)), "eos_model" => eos_model(eos), "phi_start" => st.phi0,
                             "phi_end" => st.phi, "steps" => st.steps, "P_ref_Pa" => o.P_ref, "anchor" => String(o.anchor),
                             "g" => g, "mpi_ranks" => par.nranks, "threads" => Threads.nthreads(), "hdf5_io" => String(io),
                             "stop_reason" => String(st.reason), "gn_decrement" => st.gn_decrement,
                             "units" => "SI: Pgas Pa, rho kg m-3, T K, B T, z m (top first); arrays Julia (x, y, z), h5py (z, y, x)")
        merge!(a, view_attrs(vw))
        coop_write(par, out, slabs, small, a; io = io)
        clear_failure_record(par, out)
        logm("wrote $out")
    finally
        free_embedded!(ws)
    end
    return status
end

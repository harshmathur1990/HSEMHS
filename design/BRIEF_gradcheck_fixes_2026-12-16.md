# Brief: fixes from the gradient check (16 Dec 2026)

**Background.** A gradient check on `main` (b3fd87a) found the derivatives through column-hse-ltau correct (VJP and JVP),
but turned up the items below. Full results, scripts and logs: `out/gradcheck_2026-12-16/` (`HANDOFF.md` there;
`out` is git-ignored, under `/mn/stornext/d9/data/harshm/data/hsemhs/out/`). Work on a new branch from `main`. Runs go on
hyades14: `source ~/loadgcc.sh`, then `/tmp/julia-1.12.3/bin/julia`; the `run_*.sh` scripts there show the commands.

**To fix.**
1. **column-hse-logm JVP is wrong for ln P and P.** `tangent_embedded!` (`src/Tangent.jl`) in `:column_hse_logm` gives
   ln P and P tangents with relative error 1.0 against finite differences; its other outputs, and the JVP-vs-VJP
   dot-product check, are fine. That the VJP agrees suggests the bug is in how those two outputs are filled or mapped
   (P = μ g m on the mass axis), not in the core tangent. Reproduce with `jvp_stress.jl`, find the cause, fix it.
2. **No JVP test.** Add one to `test/test_adjoint.jl`, based on `jvp_stress.jl`: finite differences per output in
   ln T and B directions, and ⟨ȳ, J δa⟩ = ⟨Jᵀȳ, δa⟩, for the column modes (ltau variants and logm). Mind the round-off
   in B directions for z (z ~ 1.6e8 m, B effect ~ 0.1 m): use a large step or a relative tolerance on z, as
   `jvp_bdiag.jl` shows.
3. **`adjoint_embedded!` silently returns a wrong gradient on `:not_stationary`.** mhs-poisson-z at the default
   `polish = 0` gives adjoint errors up to 177%, some with the wrong sign, and always reports `:not_stationary`
   (`src/Adjoint.jl` ~206, 299; `adj_21.txt`). Make it warn or refuse on `:not_stationary`, and consider whether the
   default `polish` should change. Choose, say why, and test it.

**Beyond the list.** While working, look for other derivative problems in nearby code and report what you find, with
evidence (a failing check, numbers). Fix one only when it is clearly a bug and the fix is small. Otherwise list it as an
open item. Candidates: the other modes' JVPs, the table-break one-sided derivatives, and whether a later
`solve_embedded!` reliably invalidates the record.

**Done means.** The full test suite passes on hyades. Report each item with before and after numbers, anything you found
on your own, and anything left unverified. Do not merge or push without the user's approval.

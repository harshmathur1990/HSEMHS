# Forward tangent of the recorded equilibrium: column HSE (analytic, no perturbed reconstructions) and the Poisson modes
# (the implicit-function tangent with the full Hessian, its products and mixed term by central differences).

"""Replay a recorded Heun column and propagate a ln-temperature direction, including state-dependent step lengths.
`buf`: scratch (ln P, z of length n and the substep states, two vectors) reused across columns, else allocated."""
function column_tau_tangent!(ud,zd,X,Xd,axis,eos,g,tape;mu=1.0,mass=false,buf=nothing)
    P=PoissonTau; n=length(X)
    u,z,states=buf===nothing ? (zeros(n),zeros(n),(Float64[],Float64[])) : buf
    P.hse_tau_replay!(u,z,X,axis,eos,g,tape;mu,mass,st=states) || invalid("recorded column tangent left the EOS table")
    fill!(ud,0);fill!(zd,0)
    if !mass
        _,_,_,rx,ry,_,_,cx,cy,_=state_d(eos,X[1],u[1])
        ud[1]=(rx-cx)/(1-ry+cy)*Xd[1]
    end
    ld=ud[1];zzd=0.0;xd=0.0
    for s in eachindex(tape.k)
        k=tape.k[s]; a=log(10.0)*axis[k]; b=log(10.0)*axis[k+1]
        (s==1 || tape.k[s-1]!=k) && (xd=0.0)
        x=states[1][s];l=states[2][s];w=(x-a)/(b-a);slope=(X[k+1]-X[k])/(b-a)
        dX=(1-w)*Xd[k]+w*Xd[k+1]+slope*xd
        f1,g1,fx,fl,gx,gl=P.rhs_d(eos,(1-w)*X[k]+w*X[k+1],x,l,mu,g,mass)
        f1d=fx*dX+fl*ld+f1*xd;g1d=gx*dX+gl*ld+g1*xd
        h=P.heun_h(tape.br[s],tape.nq[s],b,x,f1)
        hd=tape.br[s]==0 ? -xd/4.0^tape.nq[s] : abs(f1)>1e-30 ? -h*f1d/f1 : 0.0
        x2=x+h; x2d=xd+hd; l2=l+h*f1;l2d=ld+hd*f1+h*f1d
        w2=(x2-a)/(b-a);dX2=(1-w2)*Xd[k]+w2*Xd[k+1]+slope*x2d
        f2,g2,fx2,fl2,gx2,gl2=P.rhs_d(eos,(1-w2)*X[k]+w2*X[k+1],x2,l2,mu,g,mass)
        f2d=fx2*dX2+fl2*l2d+f2*x2d;g2d=gx2*dX2+gl2*l2d+g2*x2d
        ld+=hd/2*(f1+f2)+h/2*(f1d+f2d)
        zzd+=hd/2*(g1+g2)+h/2*(g1d+g2d);xd=x2d
        if s==length(tape.k) || tape.k[s+1]!=k
            ud[k+1]=ld;zd[k+1]=zzd
        end
    end
    zd.-=P.interp_lt(zd,axis,0.0)
    ud,zd
end

# Bd: the B tangents (Bx, By, Bz), or nothing for none. t: the record (ws.tape), passed in so that its fields are typed.
function _alignment_tangent!(zd,ud,Xd,Bd,ws,t,u=t.res.lnP)
    P=PoissonTau;X=t.lnT;z=t.rec.z_col
    nx=ws.par.block.nx;ny=ws.par.block.ny;n=length(ws.axis)
    bx,by,bz=t.Bx,t.By,t.Bz
    lpt=buffer!(ws,:tangent_lpt);ld=buffer!(ws,:tangent_ld)
    for I in eachindex(X)
        pressure=exp(u[I]);mag=(bx[I]^2+by[I]^2+bz[I]^2)/(2P.MU0)
        lpt[I]=log(pressure+mag)
        ld[I]=(pressure*ud[I]+(Bd===nothing ? 0.0 : (bx[I]*Bd[1][I]+by[I]*Bd[2][I]+bz[I]*Bd[3][I])/P.MU0))/(pressure+mag)
    end
    # the reference the recorded solve aligned on: fixed (no tangent), or the median of the bottoms, whose tangent is
    # that of the middle column(s); the same on every rank, so either branch runs the same collectives everywhere
    fixed=t.rec.align_ref[]
    reference::Float64,rd::Float64=isfinite(fixed) ? (fixed,0.0) : _median_reference_tangent(ws,lpt,ld,n)
    for i in 1:nx,j in 1:ny
        bottom=lpt[n,j,i]
        if bottom<reference
            rho,_,_,rx,ry,_,_,_,_,_=state_d(ws.eos,X[n,j,i],u[n,j,i])
            q=exp(rho-u[n,j,i]);qrel=rx*Xd[n,j,i]+(ry-1)*ud[n,j,i]
            d=(reference-bottom)/(ws.g*q)
            shift=zd[n,j,i]-(rd-ld[n,j,i])/(ws.g*q)+d*qrel
        else
            k=n
            while k>1 && lpt[k-1,j,i]>=reference;k-=1;end
            if k==1
                shift=zd[1,j,i]
            else
                D=lpt[k,j,i]-lpt[k-1,j,i];w=(reference-lpt[k-1,j,i])/D
                wd=(rd-ld[k-1,j,i]-w*(ld[k,j,i]-ld[k-1,j,i]))/D
                shift=(1-w)*zd[k-1,j,i]+w*zd[k,j,i]+(z[k,j,i]-z[k-1,j,i])*wd
            end
        end
        for k in 1:n;zd[k,j,i]-=shift;end
    end
    zd
end

# (reference, its tangent) of the median alignment: the median bottom and the tangent of the middle column(s). Collective.
function _median_reference_tangent(ws,lpt,ld,n)
    P=PoissonTau
    bottoms=vec(copy(lpt[n,:,:]));reference=P.gquantiles(ws.par,[bottoms],0.5)[1]
    weights=P.gquantile_vjp(ws.par,bottoms,0.5,1.0)
    reference,P.gsum(ws.par,sum(weights.*vec(ld[n,:,:])))
end

"""Tangent of the last recorded solve in ln-temperature and magnetic directions (collective): column HSE on log τ, column
mass or the height grid (analytic: the recorded steps replayed, no perturbed reconstructions), and the Poisson modes
(mhs-poisson-ltau, -logm, -z: the implicit-function tangent of the stationary point, the transpose of
`adjoint_embedded!`'s, with the full Hessian; its Hessian products, its mixed term ∂G/∂a δa and the heights of the
solution are directional central differences, the layer medians' derivatives analytic with the adjoint's quantile
weights, τ₅₀₀ on the height grid analytic at the recorded top closures). All arrays are rank-local (vertical,y,x).
The record, EOS cells, step branches, quantile ties and pressure boundary match adjoint_embedded!.
Bx, By, Bz: the B direction (none: zero; a rank without one while another has one takes zeros). `out`: an
`EquilibriumCotangent` of an earlier call to overwrite, instead of a new one (the tangents are returned in its fields).
The Poisson modes differentiate the stationary point, as the adjoint does: a recorded state that is not stationary (its
undamped Newton decrement above `stationary_tol` or not computable, `recorded_stationarity`) or an implicit-function solve that ends
abnormally (`cg_accepted`) has no such tangent, and `on_not_stationary` decides as in `adjoint_embedded!`: `:error`
(default) refuses, `:warn` returns it with a warning, `:ignore` silently."""
function tangent_embedded!(ws::EmbeddedWorkspace,Xd;Bx=nothing,By=nothing,Bz=nothing,out=nothing,
        on_not_stationary::Symbol=:error,stationary_tol::Real=1e-6)
    Bs=(Bx,By,Bz)
    agree(ws.par.comm,"tangent_embedded!") do
        ws.mode in EMBEDDED_MODES || invalid("no analytic tangent for mode :$(ws.mode)")
        on_not_stationary in (:error,:warn,:ignore) || invalid("on_not_stationary must be :error, :warn or :ignore, got :$on_not_stationary")
        ws.tape!==nothing && ws.tape.valid && !ws.tape.ne_given || invalid("tangent needs a valid recorded solve")
        if gn_mode(ws.mode)
            po=ws.poisson isa PoissonMassOptions ? ws.poisson.opts : ws.poisson   # not `o`: the function assigns that, a capture would box it
            (po.horiz_weight==1 && po.lnp_bound==0 && po.cut_dlnp==0) || invalid("the recorded solve used horiz_weight, "*
                "lnp_bound or cut_dlnp, which change the objective the tangent differentiates; it has no tangent")
            (po.balance_model==:legacy && po.height_reference in (:cut,:auto)) || invalid("the recorded solve used balance_model = "*
                "$(po.balance_model), height_reference = $(po.height_reference); the tangent supports :legacy, :cut only")
        end
        size(Xd)==size(ws.tape.lnT) && all(isfinite,Xd) || invalid("invalid ln-temperature direction")
        all(isnothing,Bs) || all(b->b!==nothing && size(b)==size(Xd) && all(isfinite,b),Bs) || invalid("invalid magnetic tangent")
        out===nothing || out isa EquilibriumCotangent && all(nm->size(getfield(out,nm))==size(Xd),COTANGENT_FIELDS) ||
            invalid("out must be an EquilibriumCotangent of this rank's slab")
    end
    # a new name: the do-block above captures `out`, and assigning a captured variable again would box it
    o=out===nothing ? EquilibriumCotangent(ws) : out
    out===nothing || for nm in COTANGENT_FIELDS;fill!(getfield(o,nm)::Array{Float64,3},0.0);end
    # every rank takes the same path (the same collectives): with a B direction on any rank, the others take zeros
    Bd=PoissonTau.gmax(ws.par,all(isnothing,Bs) ? 0.0 : 1.0)==0 ? nothing :
        all(isnothing,Bs) ? (zeros(size(Xd)),zeros(size(Xd)),zeros(size(Xd))) : Bs
    if gn_mode(ws.mode) || ws.mode===:mhs_poisson_z
        a=recorded_stationarity(ws)
        a.accepted && a.decrement<=stationary_tol || _not_stationary(on_not_stationary,"tangent_embedded!($(ws.mode)): "*
            "the recorded solve is not at the stationary point the tangent differentiates ($(_stationarity_text(a)); at most "*
            "$stationary_tol is stationary); its tangent would be wrong. Solve with polish ≥ 3 in the Poisson options")
    end
    gn_mode(ws.mode) ? _poisson_tau_tangent!(o,ws,ws.tape,Xd,Bd,on_not_stationary) :
        height_mode(ws.mode) ? _height_tangent!(o,ws,ws.tape,Xd,Bd,on_not_stationary) : _tangent!(o,ws,ws.tape,Xd,Bd)
end

"""Refuses (`on` = :error), warns (:warn) or passes (:ignore) a tangent without the derivative it claims (`msg`). Every
rank decides alike: the decrement and the solves' outcomes are global."""
_not_stationary(on,msg)=on===:ignore ? nothing : on===:error ? invalid(msg) : (@warn(msg); nothing)

"""The largest |B direction| over every rank (one reduction on every rank, a direction or not)."""
_gmaxabs_B(par,Bd)=PoissonTau.gmax(par,Bd===nothing ? 0.0 : maximum(b->maximum(abs,b;init=0.0),Bd))

# the body of tangent_embedded!, behind a function barrier: ws.tape is untyped, its fields are concrete here
function _tangent!(out,ws,t,Xd,Bd)
    X=t.lnT;u=t.res.lnP;mass=mass_mode(ws.mode)
    ud=out.lnP;zd=out.z
    _column_replay_tangent!(ud,zd,ws,t,Xd)
    ws.column.align=="ptot" && _alignment_tangent!(zd,ud,Xd,Bd,ws,t)
    nx=ws.par.block.nx;ny=ws.par.block.ny;eos=ws.eos;axis=ws.axis
    for I in eachindex(X)
        r,n_,c,rx,ry,nx_,ny_,cx,cy,_=state_d(eos,X[I],u[I])
        out.Pgas[I]=exp(u[I])*ud[I];out.rho[I]=exp(r)*(rx*Xd[I]+ry*ud[I])
        out.ne[I]=exp(n_)*(nx_*Xd[I]+ny_*ud[I]);out.chi500[I]=exp(c)*(cx*Xd[I]+cy*ud[I])
    end
    mass && _mass_tau_tangent!(out,ws,X,u,Xd,ud)
    gauge=0.0
    for i in 1:nx,j in 1:ny
        gauge+=mass ? _gauge_tangent(zd,out.logtau500,@view(t.res.logtau500[:,j,i]),t.rec.z_al,j,i) :
                      _gauge_tangent(zd,nothing,axis,nothing,j,i)
    end
    shift=PoissonTau.gsum(ws.par,gauge)/(ny*ws.par.NX);zd.-=shift
    out
end

# the replay of every recorded Heun column: the tangents of its ln P (ud) and its heights before the alignment (zd)
function _column_replay_tangent!(ud,zd,ws,t,Xd)
    X=t.lnT;mass=mass_mode(ws.mode);nx=ws.par.block.nx;ny=ws.par.block.ny;n=length(ws.axis)
    tapes=t.rec.tapes;axis=ws.axis;eos=ws.eos;g=ws.g;mu=ws.view.mu
    T=Tuple{Vector{Float64},Vector{Float64},Tuple{Vector{Float64},Vector{Float64}}}
    pool=presize_replay!(scratch_pool!(ws,:tangent_replay,T,()->(zeros(n),zeros(n),(Float64[],Float64[]))),tapes,3)
    @cols i j nx ny begin
        buf=take_scratch!(pool)                            # per chunk: the replay of column_tau_tangent!
    end begin
        column_tau_tangent!(@view(ud[:,j,i]),@view(zd[:,j,i]),@view(X[:,j,i]),@view(Xd[:,j,i]),
            axis,eos,g,tapes[j,i];mu,mass,buf)
    end
    ud,zd
end

# τ₅₀₀ and log τ₅₀₀ tangents on the mass axis (the trapezoid of `logtau_mass`)
function _mass_tau_tangent!(out,ws,X,u,Xd,ud)
    nx=ws.par.block.nx;ny=ws.par.block.ny
    for i in 1:nx,j in 1:ny
        tau=0.0;td=0.0;previous=0.0;pd=0.0
        for k in eachindex(ws.axis)
            r,_,c,rx,ry,_,_,cx,cy,_=state_d(ws.eos,X[k,j,i],u[k,j,i])
            f=exp(c-r+log(10.0)*ws.axis[k]);fd=f*((cx-rx)*Xd[k,j,i]+(cy-ry)*ud[k,j,i])
            if k==1;tau=f;td=fd
            else;h=(log(10.0)*ws.axis[k]-log(10.0)*ws.axis[k-1])/2;tau+=h*(previous+f);td+=h*(pd+fd);end
            previous=f;pd=fd;out.tau500[k,j,i]=td;out.logtau500[k,j,i]=td/(tau*log(10.0))
        end
    end
end

# the tangent of column (j, i)'s z(τ = 1) on `axis` (log10 τ); on the mass axis (logtau, z_al given) with the tangent of
# log τ, which moves the point where log τ = 0
function _gauge_tangent(zd,logtau,axis,z_al,j,i)
    k,w=PoissonTau.lt_bracket(axis,0.0)
    derivative=(1-w)*zd[k,j,i]+w*zd[k+1,j,i]
    if logtau!==nothing
        derivative-=(z_al[k+1,j,i]-z_al[k,j,i])*((1-w)*logtau[k,j,i]+w*logtau[k+1,j,i])/(axis[k+1]-axis[k])
    end
    derivative
end

# ---- the Poisson modes on the τ and mass axes ------------------------------------------------------------------------
# The transpose, step for step, of `poisson_tau_adjoint!` (HSEMHS-Scripts/design/adjoint/03): the column-HSE start (its own tangent, at
# the column's ln P), the parameters of the stationary problem it fixes (ln T, B, ln P at the cut, the heights above it,
# the weights formed at the start), the implicit-function tangent of the stationary point, H δx = −(∂G/∂a) δa, whose mixed
# term is the central difference of the exact gradient G with the parameters moved (as the adjoint's mixed term) and the
# layer scales moved along their analytic tangents, and the heights of the solution, the gauge and the outputs.

"""The tangent of the column-HSE start of the recorded Poisson solve: its ln P (ud) and gauged heights (zd)."""
function _column_start_tangent!(ud,zd,ws,t,Xd,Bd,lnP)
    _column_replay_tangent!(ud,zd,ws,t,Xd)
    ws.column.align=="ptot" && _alignment_tangent!(zd,ud,Xd,Bd,ws,t,lnP)
    mass=mass_mode(ws.mode); nx=ws.par.block.nx; ny=ws.par.block.ny
    ltd=nothing; logtau=nothing
    if mass
        logtau=PoissonTau.logtau_mass(t.lnT,lnP,ws.axis,ws.eos)
        ltd=_mass_logtau_tangent(ws,t.lnT,lnP,Xd,ud)
    end
    gauge=0.0
    for i in 1:nx,j in 1:ny
        gauge+=mass ? _gauge_tangent(zd,ltd,@view(logtau[:,j,i]),t.rec.z_al,j,i) : _gauge_tangent(zd,nothing,ws.axis,nothing,j,i)
    end
    zd.-=PoissonTau.gsum(ws.par,gauge)/(ny*ws.par.NX)
    ud,zd
end

"""The log10 τ₅₀₀ tangent of the mass axis at (X, u) along (Xd, ud) (`_mass_tau_tangent!`'s, alone)."""
function _mass_logtau_tangent(ws,X,u,Xd,ud)
    o=(tau500=zeros(size(X)),logtau500=zeros(size(X)))
    _mass_tau_tangent!(o,ws,X,u,Xd,ud)
    o.logtau500
end

"""The stationary problem of the recorded solve with its parameters moved by s along their tangents: ln T + s Xd,
B + s Bd, the start (heights z_start + s zd0, ln P u_start + s ud0, where the weights are formed), its layer scales the
recorded fixed ones or `scales` moved along their tangents (`_tau_scales_tangent`). Returns it and its start cut heights."""
function _moved_tau_problem(ws,t,s,Xd,Bd,ud0,zd0,scales)
    P=PoissonTau; rec=t.rec; o=ws.poisson; st=t.res.status
    pre=o.precond==:switch ? :block : o.precond
    mv(a,d)=a.+s.*d
    # the record's own B when it does not move (the problem never writes it)
    B=Bd===nothing ? (t.Bx,t.By,t.Bz) : (mv(t.Bx,Bd[1]),mv(t.By,Bd[2]),mv(t.Bz,Bd[3]))
    pr,c0=P.tp_setup(ws.par,ws.eos,ws.g,ws.axis,mv(t.lnT,Xd),B...,mv(rec.z_start,zd0),ws.dx,ws.dy;
        logtau_cut=los_cut(o,ws.view.mu),S=ws.fft,mu=ws.view.mu,slant=slant(ws.view),precond=pre,klow=o.klow,mass=mass_mode(ws.mode))
    P.evaluate!(pr,mv(rec.u_start,ud0),c0)
    P.tp_weights!(pr,ws.g,ws.dx;scales=scales===nothing ? st.stats["layer_scales"] :
        (H=scales.H.+s.*scales.Hd,dz=scales.dz.+s.*scales.dzd))
    pr,c0
end

"""
The ingredients of the layer scales' tangents of the recorded τ-grid solve (once per record): the medians H̄ of P/(ρ g)
and Δz̄ of the face heights that `tp_weights!` formed at the start, the weights of their order statistics in each column
(`gquantile_vjp`: the adjoint's, ties split equally) and the partials of P/(ρ g) and of the faces' a (Δz_f = Δℓ_f/2
(a_f + a_f+1), ∂ln a = −∂ln χ) in (ln T, ln P) at the layers' nodes.
"""
function _tau_scale_record(ws)
    r=get(ws.cache,:record_scales,nothing); r===nothing || return r
    P=PoissonTau; par=ws.par; pr,_=tau_problem(ws)             # evaluated at the start
    kc,n1,nt,ny,nx=pr.kc,pr.n1,pr.nt,pr.ny,pr.nx; u0=ws.tape.rec.u_start
    Hq=1 ./(pr.g.*pr.q); dz=pr.z[kc:nt-1,:,:].-pr.z[kc+1:nt,:,:]
    Hw=zeros(n1,ny,nx); Zw=zeros(n1-1,ny,nx)
    for m in 1:n1; Hw[m,:,:].=reshape(P.gquantile_vjp(par,vec(Hq[m,:,:]),0.5,1.0),ny,nx); end
    for f in 1:n1-1; Zw[f,:,:].=reshape(P.gquantile_vjp(par,vec(dz[f,:,:]),0.5,1.0),ny,nx); end
    node=[P.node(pr,m) for m in 1:n1]; half=[pr.dl[node[f]]/2 for f in 1:n1-1]
    HX=zeros(n1,ny,nx); HY=zeros(n1,ny,nx); AX=zeros(n1,ny,nx); AY=zeros(n1,ny,nx)
    for i in 1:nx,j in 1:ny,m in 1:n1
        k=node[m]
        _,_,_,rX,rY,_,_,cX,cY,_=state_d(pr.tab,pr.lT[k,j,i],u0[k,j,i]); ccX,ccY=pr.mass ? (rX,rY) : (cX,cY)
        HX[m,j,i]=-Hq[m,j,i]*rX; HY[m,j,i]=-Hq[m,j,i]*(rY-1)                       # ∂(1/(g q)) = −(1/(g q)) ∂ln q
        AX[m,j,i]=-pr.a[m,j,i]*ccX; AY[m,j,i]=-pr.a[m,j,i]*ccY                    # ∂a = −a ∂ln χ
    end
    r=(H=P.gmedians(par,Hq),dz=P.gmedians(par,dz),Hw=Hw,Zw=Zw,node=node,half=half,HX=HX,HY=HY,AX=AX,AY=AY)
    ws.cache[:record_scales]=r
end

"""The recorded τ-grid solve's layer scales and their tangents (Hd, dzd) along the start's (ln T, ln P) tangent (Xd, ud0):
each median's tangent is its order statistics' weighted tangent, as the adjoint differentiates it."""
function _tau_scales_tangent(ws,Xd,ud0)
    r=_tau_scale_record(ws); par=ws.par; n1,ny,nx=size(r.Hw)
    Hd=zeros(n1); dzd=zeros(n1-1); ad=zeros(n1)
    for i in 1:nx,j in 1:ny
        for m in 1:n1
            k=r.node[m]; ad[m]=r.AX[m,j,i]*Xd[k,j,i]+r.AY[m,j,i]*ud0[k,j,i]
            Hd[m]+=r.Hw[m,j,i]*(r.HX[m,j,i]*Xd[k,j,i]+r.HY[m,j,i]*ud0[k,j,i])
        end
        for f in 1:n1-1; dzd[f]+=r.Zw[f,j,i]*r.half[f]*(ad[f]+ad[f+1]); end
    end
    (H=r.H,dz=r.dz,Hd=PoissonTau.gsum(par,Hd),dzd=PoissonTau.gsum(par,dzd))
end

function _poisson_tau_tangent!(out,ws,t,Xd,Bd,on;cg_tol=1e-8,cg_maxit=1000)
    P=PoissonTau; res=t.res; X=t.lnT; par=ws.par; mass=mass_mode(ws.mode); st=res.status
    nk,ny,nx=size(X); kc=st.stats["cut_level"]
    lnP0=log.(res.Pgas_start)
    ud0=zeros(size(X)); zd0=zeros(size(X))
    _column_start_tangent!(ud0,zd0,ws,t,Xd,Bd,lnP0)
    ud=out.lnP; u=res.lnP
    shift=get(st.stats,"gauge_shift_m",0.0); zpre=res.z.+shift; c=zpre[kc,:,:]
    zpd=zeros(size(X))                                            # the tangent of the heights before the final gauge
    gmaxabs(a)=P.gmax(par,maximum(abs,a;init=0.0))
    bscale=max(gmaxabs(t.Bx),gmaxabs(t.By),gmaxabs(t.Bz),1e-6)
    pscale=max(gmaxabs(Xd),gmaxabs(ud0),gmaxabs(zd0)/1e5,_gmaxabs_B(par,Bd)/bscale)
    if start_accepted(st,ws.poisson) || pscale==0     # the start accepted: the solution is the start
        ud.=ud0; zpd.=zd0
    else
        scales=get(st.stats,"layer_scales_fixed",false) ? nothing : _tau_scales_tangent(ws,Xd,ud0)
        # the mixed term: the gradient at the solution with the parameters moved (u at and above the cut: the start's)
        ε=P.HVP_STEP[]/pscale
        prp,_=_moved_tau_problem(ws,t,ε,Xd,Bd,ud0,zd0,scales); prm,_=_moved_tau_problem(ws,t,-ε,Xd,Bd,ud0,zd0,scales)
        function moved_gradient(pr,s)
            us=copy(u); @views us[1:kc,:,:].+=s.*ud0[1:kc,:,:]
            g=P.resid_vjp(pr,us,c); P.to_slots(pr,g.cbar,g.ubar)
        end
        m=(moved_gradient(prp,ε).-moved_gradient(prm,-ε))./(2ε)
        r=recorded_newton(ws); restore_newton!(r); op=r.op
        δ=zeros(size(m)); flag=Ref(:none)
        its,rel=P.pcg!(op.Hop!,op.Mop!,par,r.pr,δ,op.proj!(.-m);tol=cg_tol,maxit=cg_maxit,flag=flag)
        restore_newton!(r)
        cg_accepted(flag[],rel) || _not_stationary(on,"tangent_embedded!($(ws.mode)): the implicit-function solve ended "*
            "with $(flag[]) at relative residual $rel after $its iterations; its tangent would be wrong")
        # the null modes of the cut heights are the start's
        for (N,n2) in zip(op.nulls,op.nn)
            δ[1,:,:].+=(P.gsum(par,sum(N.*@view(zd0[kc,:,:])))/n2).*N
        end
        ud.=ud0; @views ud[kc+1:nk,:,:].=δ[2:end,:,:]
        # the heights of the solution (z_kc = c, c + zrel above, the trapezoid of a below): central differences of
        # `evaluate!` with the state and the parameters moved together, on the mixed term's moved problems when its step
        # suits the state's tangent too
        dscale=max(gmaxabs(@view δ[2:end,:,:]),gmaxabs(@view δ[1,:,:])/1e5)
        ε2,hp,hm=dscale<=pscale ? (ε,prp,prm) : (P.HVP_STEP[]/dscale,nothing,nothing)
        hp===nothing && (hp=first(_moved_tau_problem(ws,t,ε2,Xd,Bd,ud0,zd0,scales));
                         hm=first(_moved_tau_problem(ws,t,-ε2,Xd,Bd,ud0,zd0,scales)))
        heights(pr,s)=(P.evaluate!(pr,u.+s.*ud,c.+s.*@view(δ[1,:,:])); copy(pr.z))
        zpd.=(heights(hp,ε2).-heights(hm,-ε2))./(2ε2)
    end
    # the outputs: the state at (X, u), on the mass axis log τ, and the gauge of the solution's heights
    for I in eachindex(X)
        r,n_,cc,rx,ry,nx_,ny_,cx,cy,_=state_d(ws.eos,X[I],u[I])
        out.Pgas[I]=exp(u[I])*ud[I];out.rho[I]=exp(r)*(rx*Xd[I]+ry*ud[I])
        out.ne[I]=exp(n_)*(nx_*Xd[I]+ny_*ud[I]);out.chi500[I]=exp(cc)*(cx*Xd[I]+cy*ud[I])
    end
    mass && _mass_tau_tangent!(out,ws,X,u,Xd,ud)
    gauge=0.0
    for i in 1:nx,j in 1:ny
        gauge+=mass ? _gauge_tangent(zpd,out.logtau500,@view(res.logtau500[:,j,i]),zpre,j,i) :
                      _gauge_tangent(zpd,nothing,ws.axis,nothing,j,i)
    end
    out.z.=zpd.-P.gsum(par,gauge)/(ny*par.NX)
    out
end

# ---- the height grid: column HSE and the Poisson step -----------------------------------------------------------------
# The transposes of `column_z_adjoint!` and `poisson_z_adjoint!`: the RK4 columns with their recorded substep counts,
# the Lorentz force of B, the implicit-function tangent of the stationary region with the anchor mean held at the start's
# (the constraint the polish restores; the adjoint's multiplier), the hydrostatic continuation above the cut, the state
# and τ₅₀₀ (the integration's tangent at the forward's top closures).

"""The tangent of `rk4_seg`'s u along (u0d, Xad, Xbd): returns (u, u̇)."""
function rk4_seg_tangent(eos,za,Xa,zb,Xb,zs,ze,u0,u0d,n::Int,g,Xad,Xbd)
    h=(ze-zs)/n; u=u0; ud=u0d
    @inbounds for s in 0:n-1
        z0=zs+s*h; z1=s==n-1 ? ze : zs+(s+1)*h; zh=z0+0.5*(z1-z0); hs=z1-z0
        w0=xlin_w(za,zb,z0); wh=xlin_w(za,zb,zh); w1=xlin_w(za,zb,z1)
        X0=xlin(za,Xa,zb,Xb,z0); Xh=xlin(za,Xa,zb,Xb,zh); X1=xlin(za,Xa,zb,Xb,z1)
        X0d=(1-w0)*Xad+w0*Xbd; Xhd=(1-wh)*Xad+wh*Xbd; X1d=(1-w1)*Xad+w1*Xbd
        k1,k1X,k1u=rk4_k(eos,X0,u,g); k1d=k1X*X0d+k1u*ud; u2=u+0.5hs*k1; u2d=ud+0.5hs*k1d
        k2,k2X,k2u=rk4_k(eos,Xh,u2,g); k2d=k2X*Xhd+k2u*u2d; u3=u+0.5hs*k2; u3d=ud+0.5hs*k2d
        k3,k3X,k3u=rk4_k(eos,Xh,u3,g); k3d=k3X*Xhd+k3u*u3d; u4=u+hs*k3; u4d=ud+hs*k3d
        k4,k4X,k4u=rk4_k(eos,X1,u4,g); k4d=k4X*X1d+k4u*u4d
        u+=hs/6*(k1+2k2+2k3+k4); ud+=hs/6*(k1d+2k2d+2k3d+k4d)
    end
    u,ud
end

"""The tangent of `hse_column_replay!`'s ln P along Xd into `ud` (ln P_ref is a constant); `u`: the recorded column."""
function hse_column_tangent!(ud,u,X,Xd,z,eos,o::HSEOpts,tape::RK4Tape)
    lp=log(o.P_ref); ak=anchor_node(o,length(z)); fill!(ud,0.0)
    @inbounds for e in eachindex(tape.ka)
        ka=tape.ka[e]; kb=tape.kb[e]; src=tape.src[e]
        ud[kb]=rk4_seg_tangent(eos,z[ka],X[ka],z[kb],X[kb],tape.zs[e],z[kb],src==0 ? lp : u[src],src==0 ? 0.0 : ud[src],
            Int(tape.n[e]),o.g,Xd[ka],Xd[kb])[2]
    end
    ud
end

"""The tangent of τ₅₀₀ of the height grid (vertical columns or inclined rays, as `height_state!` and `inclined_state!`)
at the recorded χ along χ̇, each column's or ray's top closure the forward's (`tau_column_jvp!`; the transpose of
`height_tau_vjp!`)."""
function _height_tau_tangent!(taud,ws,chi,chid)
    o=ws.column; z=ws.axis; nk,ny,nx=size(chi); t=slant(ws.view)
    if t==(0.0,0.0)
        pool=scratch_pool!(ws,:height_tau_jvp,Vector{Float64},()->zeros(nk))
        @cols i j nx ny begin
            tc=take_scratch!(pool)                     # per chunk
        end begin
            @inbounds begin
                m=tau_column!(tc,@view(chi[:,j,i]),z;top=o.tau_top,H_max=o.H_max,mu=o.mu)
                tau_column_jvp!(@view(taud[:,j,i]),@view(chi[:,j,i]),@view(chid[:,j,i]),z,m;mu=o.mu)
            end
        end
    else
        ttm=zeros(UInt8,ny,nx)
        inclined_tau!(similar(chi),zeros(ny,nx),ttm,ws.par,chi,z,ws.dx,ws.dy,ws.view.mu,t;top=o.tau_top,H_max=o.H_max)
        inclined_tau_jvp!(taud,ws.par,chi,chid,z,ws.dx,ws.dy,ws.view.mu,t,ttm)
    end
    taud
end

"""
The ingredients of the layer scales' tangents of the recorded mhs-poisson-z solve (once per record): the medians H̄ of
P/(ρ g) over its solved levels that `zprob` formed at the start, their order statistics' weights in each column
(`gquantile_w`: the adjoint's) and the partials of P/(ρ g) in (ln T, ln P).
"""
function _z_scale_record(ws,R)
    r=get(ws.cache,:record_scales,nothing); r===nothing || return r
    t=ws.tape; par=ws.par; X=t.lnT[R,:,:]; u0=log.(t.res.Pgas_start[R,:,:]); n,ny,nx=size(X)
    qq=similar(u0); QX=similar(u0); QY=similar(u0)
    for idx in eachindex(u0)
        lr,_,_=lnrho_dY(ws.eos,X[idx],u0[idx]); qq[idx]=1/(ws.g*exp(lr-u0[idx]))   # as `zprob`
        _,_,_,rX,rY,_,_,_,_,_=state_d(ws.eos,X[idx],u0[idx]); QX[idx]=-qq[idx]*rX; QY[idx]=-qq[idx]*(rY-1)
    end
    W=zeros(n,ny,nx)
    for k in 1:n; W[k,:,:].=reshape(PoissonZ.gquantile_w(par,vec(qq[k,:,:]),1.0),ny,nx); end
    r=(H=PoissonTau.gmedians(par,qq),W=W,QX=QX,QY=QY)
    ws.cache[:record_scales]=r
end

"""The recorded mhs-poisson-z solve's layer scales H̄ and their tangents Hd along the start's (ln T, ln P) tangent."""
function _z_scales_tangent(ws,R,Xd,ud0)
    r=_z_scale_record(ws,R); n,ny,nx=size(r.W); Hd=zeros(n)
    for i in 1:nx,j in 1:ny,k in 1:n
        kk=R[k]; Hd[k]+=r.W[k,j,i]*(r.QX[k,j,i]*Xd[kk,j,i]+r.QY[k,j,i]*ud0[kk,j,i])
    end
    (H=r.H,Hd=PoissonTau.gsum(ws.par,Hd))
end

function _height_tangent!(out,ws,t,Xd,Bd,on=:error;cg_tol=1e-10,cg_maxit=1000)
    res=t.res; X=t.lnT; z=ws.axis; par=ws.par; st=res.status; nk,ny,nx=size(X)
    oo=hse_opts(ws.column,ws.g); tapes=t.rec.rk4
    lnP0=log.(res.Pgas_start); ud0=zeros(size(X))
    @cols i j nx ny begin
        @inbounds hse_column_tangent!(@view(ud0[:,j,i]),@view(lnP0[:,j,i]),@view(X[:,j,i]),@view(Xd[:,j,i]),z,ws.eos,oo,tapes[j,i])
    end
    ud=out.lnP; u=res.lnP
    if ws.mode===:column_hse_z
        ud.=ud0
    else
        kc=st.stats["cut_level"]; R=kc:nk; n=length(R)
        if start_accepted(st,ws.poisson)
            ud[R,:,:].=ud0[R,:,:]
        else
            o=ws.poisson; fixed=get(st.stats,"layer_scales_fixed",false)
            gmaxabs(a)=PoissonTau.gmax(par,maximum(abs,a;init=0.0))
            bscale=max(gmaxabs(t.Bx),gmaxabs(t.By),gmaxabs(t.Bz),1e-6)
            pscale=max(gmaxabs(Xd),gmaxabs(ud0),_gmaxabs_B(par,Bd)/bscale)
            scales=fixed ? nothing : _z_scales_tangent(ws,R,Xd,ud0)
            L0=Bd===nothing ? PoissonZ.lorentz(par,t.Bx,t.By,t.Bz,z,ws.dx,ws.dy) : nothing    # B fixed: one Lorentz force
            function problem(s)                       # the stationary problem with ln T, B, the start and the scales moved by s
                L=Bd===nothing ? L0 : PoissonZ.lorentz(par,t.Bx.+s.*Bd[1],t.By.+s.*Bd[2],t.Bz.+s.*Bd[3],z,ws.dx,ws.dy)
                PoissonZ.zprob(par,ws.eos,ws.g,X.+s.*Xd,L...,exp.(lnP0.+s.*ud0),z,ws.dx,ws.dy;zcut=o.z_cut_m,
                    anchor_w=o.anchor_w,S=ws.fft,layer_scales=fixed ? st.stats["layer_scales"] : (H=scales.H.+s.*scales.Hd,))[1]
            end
            uR=u[R,:,:]; G=similar(uR); Rx,Ry,Rz=similar(uR),similar(uR),zeros(n-1,ny,nx)
            m=zeros(size(uR))
            if pscale>0
                ε=1e-7*max(gmaxabs(uR),1.0)/pscale    # the step of the adjoint's mixed term (relative to ln P's size)
                PoissonZ.gradphi!(G,problem(ε),uR,Rx,Ry,Rz); m.=G
                PoissonZ.gradphi!(G,problem(-ε),uR,Rx,Ry,Rz); m.=(m.-G)./(2ε)
            end
            r=recorded_newton(ws); restore_newton!(r); op=r.op
            # the anchor mean is the start's: δu = y + β c, c·y = 0, with P H (y + β c) = −P m
            β=PoissonTau.gsum(par,sum(op.c.*@view(ud0[R,:,:])))/op.cc
            Hc=op.hv!(similar(uR),β.*op.c)
            y=zeros(size(uR)); flag=Ref(:none)
            its,rel=PoissonZ.pcg!(op.Hop!,op.Mop!,par,r.pr,y,op.proj!(.-(m.+Hc));tol=cg_tol,maxit=cg_maxit,flag=flag)
            restore_newton!(r)
            cg_accepted(flag[],rel) || _not_stationary(on,"tangent_embedded!($(ws.mode)): the implicit-function solve "*
                "ended with $(flag[]) at relative residual $rel after $its iterations; its tangent would be wrong")
            ud[R,:,:].=y.+β.*op.c
        end
        # above the cut: u_k − u_{k+1} + Δz g (q_k + q_{k+1})/2 = 0, from u_kc up
        @cols i j nx ny begin
            @inbounds for k in kc-1:-1:1
                Δz=z[k]-z[k+1]; c=Δz*ws.g/2
                r0,_,_,rX0,rY0,_,_,_,_,_=state_d(ws.eos,X[k,j,i],u[k,j,i])
                r1,_,_,rX1,rY1,_,_,_,_,_=state_d(ws.eos,X[k+1,j,i],u[k+1,j,i])
                q0=exp(r0-u[k,j,i]); q1=exp(r1-u[k+1,j,i])
                ud[k,j,i]=(ud[k+1,j,i]*(1-c*q1*(rY1-1))-c*(q0*rX0*Xd[k,j,i]+q1*rX1*Xd[k+1,j,i]))/(1+c*q0*(rY0-1))
            end
        end
    end
    for I in eachindex(X)
        r,n_,cc,rx,ry,nx_,ny_,cx,cy,_=state_d(ws.eos,X[I],u[I])
        out.Pgas[I]=exp(u[I])*ud[I];out.rho[I]=exp(r)*(rx*Xd[I]+ry*ud[I])
        out.ne[I]=exp(n_)*(nx_*Xd[I]+ny_*ud[I]);out.chi500[I]=exp(cc)*(cx*Xd[I]+cy*ud[I])
    end
    # τ₅₀₀: the integration's tangent at the recorded top closures (zero where τ is zero: the top with top = :zero)
    _height_tau_tangent!(out.tau500,ws,res.chi500,out.chi500)
    out.logtau500.=ifelse.(res.tau500.>0,out.tau500./(res.tau500.*log(10.0)),0.0)
    out
end

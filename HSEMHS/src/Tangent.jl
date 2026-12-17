# Forward tangent of recorded column hydrostatic equilibrium. No perturbed reconstructions.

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
function _alignment_tangent!(zd,ud,Xd,Bd,ws,t)
    P=PoissonTau;X=t.lnT;u=t.res.lnP;z=t.rec.z_col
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

"""Analytic tangent of the last recorded column HSE solve in ln-temperature and magnetic directions.
Supports log-tau and column-mass modes. All arrays are rank-local (vertical,y,x).
The record, EOS cells, step branches, quantile ties and pressure boundary match adjoint_embedded!.
Bx, By, Bz: the B direction (none: zero). `out`: an `EquilibriumCotangent` of an earlier call to overwrite, instead of a
new one (the tangents are returned in its fields)."""
function tangent_embedded!(ws::EmbeddedWorkspace,Xd;Bx=nothing,By=nothing,Bz=nothing,out=nothing)
    Bs=(Bx,By,Bz)
    agree(ws.par.comm,"tangent_embedded!") do
        ws.mode in (:column_hse_ltau,:column_hse_logm) || invalid("analytic tangent currently requires column HSE on log tau or column mass")
        ws.tape!==nothing && ws.tape.valid && !ws.tape.ne_given || invalid("tangent needs a valid recorded solve")
        size(Xd)==size(ws.tape.lnT) && all(isfinite,Xd) || invalid("invalid ln-temperature direction")
        all(isnothing,Bs) || all(b->b!==nothing && size(b)==size(Xd) && all(isfinite,b),Bs) || invalid("invalid magnetic tangent")
        out===nothing || out isa EquilibriumCotangent && all(nm->size(getfield(out,nm))==size(Xd),COTANGENT_FIELDS) ||
            invalid("out must be an EquilibriumCotangent of this rank's slab")
    end
    # a new name: the do-block above captures `out`, and assigning a captured variable again would box it
    o=out===nothing ? EquilibriumCotangent(ws) : out
    out===nothing || for nm in COTANGENT_FIELDS;fill!(getfield(o,nm)::Array{Float64,3},0.0);end
    _tangent!(o,ws,ws.tape,Xd,all(isnothing,Bs) ? nothing : Bs)
end

# the body of tangent_embedded!, behind a function barrier: ws.tape is untyped, its fields are concrete here
function _tangent!(out,ws,t,Xd,Bd)
    X=t.lnT;u=t.res.lnP;mass=mass_mode(ws.mode)
    ud=out.lnP;zd=out.z
    nx=ws.par.block.nx;ny=ws.par.block.ny;n=length(ws.axis)
    tapes=t.rec.tapes;axis=ws.axis;eos=ws.eos;g=ws.g;mu=ws.view.mu
    T=Tuple{Vector{Float64},Vector{Float64},Tuple{Vector{Float64},Vector{Float64}}}
    pool=presize_replay!(scratch_pool!(ws,:tangent_replay,T,()->(zeros(n),zeros(n),(Float64[],Float64[]))),tapes,3)
    @cols i j nx ny begin
        buf=take_scratch!(pool)                            # per chunk: the replay of column_tau_tangent!
    end begin
        column_tau_tangent!(@view(ud[:,j,i]),@view(zd[:,j,i]),@view(X[:,j,i]),@view(Xd[:,j,i]),
            axis,eos,g,tapes[j,i];mu,mass,buf)
    end
    ws.column.align=="ptot" && _alignment_tangent!(zd,ud,Xd,Bd,ws,t)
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

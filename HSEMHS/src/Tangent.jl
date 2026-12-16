# Forward tangent of recorded column hydrostatic equilibrium. No perturbed reconstructions.

"""Replay a recorded Heun column and propagate a ln-temperature direction, including state-dependent step lengths."""
function column_tau_tangent!(ud,zd,X,Xd,axis,eos,g,tape;mu=1.0,mass=false)
    P=PoissonTau; n=length(X); u=zeros(n); z=zeros(n); states=(Float64[],Float64[])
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

function _alignment_tangent!(zd,ud,Xd,Bd,ws)
    P=PoissonTau;t=ws.tape;X=t.lnT;u=t.res.lnP;z=t.rec.z_col
    nx=ws.par.block.nx;ny=ws.par.block.ny;n=length(ws.axis)
    bx,by,bz=t.Bx,t.By,t.Bz
    lpt=zeros(size(X));ld=similar(lpt)
    for I in eachindex(X)
        pressure=exp(u[I]);mag=(bx[I]^2+by[I]^2+bz[I]^2)/(2P.MU0)
        lpt[I]=log(pressure+mag)
        ld[I]=(pressure*ud[I]+(bx[I]*Bd[1][I]+by[I]*Bd[2][I]+bz[I]*Bd[3][I])/P.MU0)/(pressure+mag)
    end
    # the reference the recorded solve aligned on: fixed (no tangent), or the median of the bottoms, whose tangent is
    # that of the middle column(s); the same on every rank, so either branch runs the same collectives everywhere
    fixed=t.rec.align_ref[]
    if isfinite(fixed)
        reference=fixed;rd=0.0
    else
        bottoms=vec(copy(lpt[n,:,:]));reference=P.gquantiles(ws.par,[bottoms],0.5)[1]
        weights=P.gquantile_vjp(ws.par,bottoms,0.5,1.0)
        rd=P.gsum(ws.par,sum(weights.*vec(ld[n,:,:])))
    end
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
        zd[:,j,i].-=shift
    end
    zd
end

"""Analytic tangent of the last recorded column HSE solve in ln-temperature and magnetic directions.
Supports log-tau and column-mass modes. All arrays are rank-local (vertical,y,x).
The record, EOS cells, step branches, quantile ties and pressure boundary match adjoint_embedded!.
"""
function tangent_embedded!(ws::EmbeddedWorkspace,Xd;Bx=zeros(size(Xd)),By=zeros(size(Xd)),Bz=zeros(size(Xd)))
    agree(ws.par.comm,"tangent_embedded!") do
        ws.mode in (:column_hse_ltau,:column_hse_logm) || invalid("analytic tangent currently requires column HSE on log tau or column mass")
        ws.tape!==nothing && ws.tape.valid && !ws.tape.ne_given || invalid("tangent needs a valid recorded solve")
        size(Xd)==size(ws.tape.lnT) && all(isfinite,Xd) || invalid("invalid ln-temperature direction")
        all(b->size(b)==size(Xd) && all(isfinite,b),(Bx,By,Bz)) || invalid("invalid magnetic tangent")
    end
    X=ws.tape.lnT;u=ws.tape.res.lnP;mass=mass_mode(ws.mode)
    out=EquilibriumCotangent(ws);ud=out.lnP;zd=out.z
    nx=ws.par.block.nx;ny=ws.par.block.ny
    @cols i j nx ny begin
        column_tau_tangent!(@view(ud[:,j,i]),@view(zd[:,j,i]),@view(X[:,j,i]),@view(Xd[:,j,i]),
            ws.axis,ws.eos,ws.g,ws.tape.rec.tapes[j,i];mu=ws.view.mu,mass)
    end
    ws.column.align=="ptot" && _alignment_tangent!(zd,ud,Xd,(Bx,By,Bz),ws)
    for I in eachindex(X)
        r,n,c,rx,ry,nx_,ny_,cx,cy,_=state_d(ws.eos,X[I],u[I])
        out.Pgas[I]=exp(u[I])*ud[I];out.rho[I]=exp(r)*(rx*Xd[I]+ry*ud[I])
        out.ne[I]=exp(n)*(nx_*Xd[I]+ny_*ud[I]);out.chi500[I]=exp(c)*(cx*Xd[I]+cy*ud[I])
    end
    if mass
        lm=log(10.0).*ws.axis
        for i in 1:nx,j in 1:ny
            tau=0.0;td=0.0;previous=0.0;pd=0.0
            for k in eachindex(ws.axis)
                r,_,c,rx,ry,_,_,cx,cy,_=state_d(ws.eos,X[k,j,i],u[k,j,i])
                f=exp(c-r+lm[k]);fd=f*((cx-rx)*Xd[k,j,i]+(cy-ry)*ud[k,j,i])
                if k==1;tau=f;td=fd
                else;h=(lm[k]-lm[k-1])/2;tau+=h*(previous+f);td+=h*(pd+fd);end
                previous=f;pd=fd;out.tau500[k,j,i]=td;out.logtau500[k,j,i]=td/(tau*log(10.0))
            end
        end
    end
    gauge=0.0
    for i in 1:nx,j in 1:ny
        axis=mass ? @view(ws.tape.res.logtau500[:,j,i]) : ws.axis
        k,w=PoissonTau.lt_bracket(axis,0.0)
        derivative=(1-w)*zd[k,j,i]+w*zd[k+1,j,i]
        if mass
            z=ws.tape.rec.z_al
            derivative-=(z[k+1,j,i]-z[k,j,i])*((1-w)*out.logtau500[k,j,i]+w*out.logtau500[k+1,j,i])/(axis[k+1]-axis[k])
        end
        gauge+=derivative
    end
    shift=PoissonTau.gsum(ws.par,gauge)/(ny*ws.par.NX);zd.-=shift
    out
end

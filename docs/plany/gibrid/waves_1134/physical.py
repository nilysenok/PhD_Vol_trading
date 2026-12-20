"""One physical model for all horizons. Projection of the analytic 842 filter derivative."""
import numpy as np
from models_v2.gl3v.gibrid.dynamic_joint_a import (
    gradient,gradient_data,parameters,sensitivities
)

H=(1,5,22)
E=np.einsum
N=150


def require(ok,why):
    if not ok:
        raise ValueError(why)


def axes(t):
    v=np.zeros((7,222))
    v[0,34]=.25
    v[1,35:52]=.2
    v[2,17:34]=.25*t[17:34]
    v[3,52:69]=.3
    i,j=np.tril_indices(17)
    v[4,69:]=.15*(i==j)
    v[5,69:]=.25*t[69:]*(i!=j)
    v[6,:17]=.1
    return v


def calendar(pi):
    require(pi.shape==(17,7) and np.all((pi>=0)&(pi<=1)),'PI')
    # Dynamic programming with a separate, unnormalised survival computation.
    p=np.zeros((7,17,22))
    p[:,:,0]=1.
    mat=[]
    for d in range(1,N+1):
        a=pi[:,(np.arange(7)+3+d)%7].T[:,:,None]
        mat.append(a*p[:,:,[0,4,21]])
        old=p
        p=old*(1-a)
        p[:,:,1:]+=old[:,:,:-1]*a
    prob=np.stack(mat,axis=2)
    rem=np.cumsum(p,axis=2)[:,:,[0,4,21]]
    require(rem.max()<=1e-20,'TAIL_MASS')
    np.testing.assert_allclose(prob.sum(2),np.ones((7,17,3)),atol=5e-14,rtol=0.)
    return prob,rem


def guard(dates,start,rv):
    require(len(dates)>0 and dates[0]>=start and dates[-1]<=start+len(rv)
            and (np.diff(dates)>0).all() and (rv>=0).all() and np.isfinite(rv).all(),'CLOCK')


def posterior(theta,c,rv,start,dates):
    """Vector of exact real-valued conditional updates for the changed parameter sets."""
    pp=[parameters.decode(t,c) for t in theta]
    phi,V,A,R=[np.stack([getattr(p,k) for p in pp])
               for k in ('phi','stationary','loading','measurement')]
    mu=np.stack([p.alpha for p in pp])-.5*np.diagonal(R,axis1=1,axis2=2)
    m=np.zeros_like(phi)
    P=V[:,:,None]*np.eye(18)
    Q=P*(1-phi**2)[:,:,None]
    move=phi[:,None,:]*phi[:,:,None]
    result=[]
    cursor=start
    for s in dates:
        while cursor<s:
            y=rv[cursor-start]
            cursor+=1
            m=m*phi
            P=P*move+Q
            take=np.flatnonzero(y>0)
            if not len(take):
                continue
            h=A[:,take]
            noise=R[:,take[:,None],take]
            D=E('bij,bkj->bik',P,h)
            S=E('bij,bjk->bik',h,D)+noise
            k=np.linalg.solve(S,D.transpose(0,2,1)).transpose(0,2,1)
            m=m+E('bik,bk->bi',k,np.log(y[take])-mu[:,take]-E('bij,bj->bi',h,m))
            t=np.eye(18)-E('bij,bjk->bik',k,h)
            P=E('bij,bkj->bik',E('bij,bjk->bik',t,P),t)+E('bij,bkj->bik',E('bij,bjk->bik',k,noise),k)
            P=.5*(P+P.transpose(0,2,1))
        result.append((m,P))
    return [(p,np.stack([a[j] for a,b in result]),np.stack([b[j] for a,b in result]))
            for j,p in enumerate(pp)]


def forward(theta,c,rv,start,dates):
    """Analytic forward sensitivities in seven specified directions, including each receipt."""
    p,d=sensitivities.decode_with_derivatives(theta,c)
    v=axes(theta)
    d={k:E('ab,b...->a...',v,b) for k,b in d.items()}
    m=np.zeros(18)
    P=np.diag(p.stationary)
    dm=np.zeros((7,18))
    dP=d['stationary'][:,:,None]*np.eye(18)
    records=[(int(start+i),[(int(j),'POSITIVE',float(y[j])) for j in np.flatnonzero(y>0)])
             for i,y in enumerate(rv) if y.any()]
    buf=iter(gradient_data.prepare(records,17).batches)
    b=next(buf,None)
    day=start-1
    out=[]
    for s in dates:
        while b is not None and b.day<s:
            args=sensitivities.propagate(p,d,m,P,dm,dP,b.day-day)
            _,_,m,P,dm,dP=gradient.innovation(p,d,*args,b)
            day=b.day
            b=next(buf,None)
        out.append(sensitivities.propagate(p,d,m,P,dm,dP,int(s)-1-day))
    return p,d,tuple(np.stack(v) for v in zip(*out))


def integrate(p,states,dates,clock,d=None):
    """Conditional means on calendar lags 2..151. Sum over the first personal h-th arrival."""
    m,P=states[:2]
    pi,rem=clock
    lam=p.loading[:,0]
    V=p.stationary
    gap=P-np.diag(V)
    # eta = a + b0 u0 + bi ui + c0 u0² + ci ui² + cross u0 ui.
    lng=np.arange(2,N+2)[None,:]
    u=p.phi[:,None]**lng
    mult=np.stack([np.broadcast_to(u[0],u[1:].shape),u[1:],np.broadcast_to(u[0]**2,u[1:].shape),
                   u[1:]**2,u[0]*u[1:]],axis=1)
    def packed(m,g):
        return np.stack((m[...,:1]*lam,m[...,1:],.5*g[...,0,:1]*lam**2,
                         .5*np.diagonal(g[...,1:,1:],axis1=-2,axis2=-1),g[...,0,1:]*lam),axis=-1)
    base=p.alpha+.5*(lam**2+V[1:])
    coeff=packed(m,gap)
    cap=np.exp(base+abs(coeff).sum(-1))
    require(np.isfinite(cap).all(),'CAP')
    out=np.empty((len(m),17,3))
    if d is not None:
        dm,dP=states[2:]
        dl=d['H'][:,:,0]
        dc=packed(dm,dP-d['stationary'][:,:,None]*np.eye(18))
        dc[:,:,:,0]+=m[:,None,:1]*dl
        dc[:,:,:,2]+=gap[:,None,0,:1]*dl*lam
        dc[:,:,:,4]+=gap[:,None,0,1:]*dl
        db=d['alpha']+lam*dl+.5*d['stationary'][:,1:]
        rates=abs(d['phi'])/(1-abs(p.phi))
        r0,ri=np.broadcast_to(rates[:,:1],dl.shape),rates[:,1:]
        sup=abs(db)+np.sum(abs(dc)+abs(coeff[:,None])*np.stack([r0,ri,2*r0,2*ri,r0+ri],-1),axis=-1)
        du=lng*p.phi[:,None]**(lng-1)*d['phi'][:,:,None]
        a,b=np.broadcast_to(du[:,:1],du[:,1:].shape),du[:,1:]
        deriv=np.stack([a,b,2*u[0]*a,2*u[1:]*b,u[0]*b+u[1:]*a],axis=2)
        z=np.empty((len(m),17,3,7))
    for day in range(7):
        ix=np.flatnonzero(dates%7==day)
        if not len(ix):
            continue
        term=np.exp(base[None,:,None]+E('nik,ikd->nid',coeff[ix],mult))
        f=E('nid,idh->nih',term,pi[day])
        out[ix]=f
        tail=cap[ix,:,None]*rem[day]
        require((f>0).all() and np.isfinite(f).all() and tail.max()<1e-13 and
                np.max(tail/f)<1e-13,'MEAN_CERT')
        if d is not None:
            # Accumulate log-derivatives as a conditional average over delay.
            weighted=term[:,:,:,None]*pi[day]
            av=E('nidh,ikd->nihk',weighted,mult)
            extra=E('nidh,rikd->nihrk',weighted,deriv)
            z[ix]=db.T[None,:,None,:]+(E('nihk,nrik->nihr',av,dc[ix])+
                  E('nihrk,nik->nihr',extra,coeff[ix]))/f[:,:,:,None]
            require((2*sup[ix].transpose(0,2,1)[:,:,None,:]*(tail/f)[...,None]).max()<1e-12,
                    'LOG_SLOPE_CERT')
    return (out,z) if d is not None else out


def predict(theta,loc,pi,rv,start,dates):
    guard(dates,start,rv)
    clock=calendar(pi)
    return np.stack([integrate(p,(m,P),dates,clock)
                     for p,m,P in posterior(theta,loc,rv,start,dates)])


def tangent(theta,loc,pi,rv,start,dates):
    guard(dates,start,rv)
    p,d,state=forward(theta,loc,rv,start,dates)
    return integrate(p,state,dates,calendar(pi),d)


def fit(theta,loc,pi,rv,start,dates,target):
    f,z=tangent(theta,loc,pi,rv,start,dates)
    r=target/f
    n=(target>0).sum(axis=0)
    require((n>0).all() and np.isfinite(r).all() and (r>=0).all(),'NO_TASK')
    coef=np.zeros((10,7))
    for j,mask in enumerate([[0],[1],[2],[3],[4,5],range(6)]+[range(7)]*4):
        col=list(mask)
        w=(target>0)/n/17.
        w*=np.ones(3)/3 if j<7 else np.eye(3)[j-7]
        u=z[:,:,:,col].reshape(-1,len(col))
        gram=E('i,ij,ik->jk',(w*r).ravel(),u,u)
        rhs=E('i,ij->j',(w*(r-1)).ravel(),u)
        raw=np.linalg.solve(gram+.001*np.eye(len(col)),rhs)
        coef[j,col]=raw/max(1.,np.linalg.norm(raw))
    return theta+E('ij,jk->ik',coef,axes(theta)),coef


def logshift(u,base,relative):
    z=np.log(u/base)
    return z+np.log(np.mean(base/u,axis=2,keepdims=True)) if relative else z


def weights(hist,relative):
    if not hist:
        return np.zeros(10)
    r,z=[],[]
    for u,j,f,x,y in hist:
        take=y>0
        r.append((y/f)[take])
        z.append(logshift(u,f,relative)[:,take])
    ratio=np.concatenate(r)
    design=np.concatenate(z,axis=1)
    lo,hi=np.zeros(10),np.ones(10)
    def slope(a):
        return a+np.sum(design*(1-ratio*np.exp(-a[:,None]*design)),axis=1)/17
    for _ in range(55):
        mid=(lo+hi)/2
        up=slope(mid)>0
        lo,hi=np.where(up,lo,mid),np.where(up,mid,hi)
    ans=np.where(slope(np.zeros(10))>=0,0,np.where(slope(np.ones(10))<=0,1,hi))
    require((abs(ans-np.clip(ans-slope(ans),0,1))<1e-10).all(),'MIX_KKT')
    return ans


def combine(U,J,F,X,hist):
    out=[U,F*U/J,X*U/J]
    for flag in [False,True]:
        w=weights(hist,flag)
        out.append(F*np.exp(w[:,None,None]*logshift(U,F,flag)))
    return np.concatenate(out)

"""K770. Moment restrictions for the gradient of one forecast."""
from decimal import Decimal as D
from math import lcm
import numpy as np
from mpmath import mp
from . import queue766 as r,queue765 as angles

U=angles.U
ONE=D(1)
ZERO=D(0)
HALF=D('.5')
TOL=D('1e-35')
DEN=lcm(*range(1,18))
KEYS='lsw'


def project(w,n):
    # Store w*DEN as integers. Neither the matrix nor the RHS uses future rows.
    p=len(w)-1
    mass=[DEN//k for k in n]
    g=mp.matrix(p)
    b=mp.matrix(p,1)
    def inner(x,y):
        return mp.mpf(sum(i*j for i,j in zip(x,y)))/(DEN*U*U)
    for i,x in enumerate(w[:-1]):
        t=[a*h for a,h in zip(x,mass)]
        b[i]=inner(t,w[-1])
        for j in range(i+1):
            g[i,j]=g[j,i]=inner(t,w[j])
    spectrum,vec=mp.eigsy(g)
    assert mp.norm(g*vec-vec*mp.diag(spectrum),mp.inf)<=mp.mpf('1e-35')*max(1,mp.norm(g,mp.inf))
    rhs=vec.T*b
    rank=0
    for i,v in enumerate(spectrum):
        if v>spectrum[p-1]*mp.mpf('1e-18'):
            rhs[i]/=v
            rank+=1
        else:
            rhs[i]=0
    beta=vec*rhs
    error=inner([a*h for a,h in zip(w[-1],mass)],w[-1])-(beta.T*b)[0]
    assert error>=-mp.mpf('1e-40')
    scale=mp.sqrt(max(0,error)*DEN/sum(mass))
    return rank,tuple(D(mp.nstr(v,74)) for v in beta),D(mp.nstr(scale,74))


def residual(w,beta,sigma):
    # Input columns in 1e-12 units. Round precisely once after centering.
    if not w:
        return []
    assert len(beta)+1==len(w)
    return [int(((r[-1]-sum((a*b for a,b in zip(r,beta)),ZERO))/sigma).to_integral_value())
            for r in zip(*w)]


def components(y,j,f):
    return (y-j)/f,int(j>0),j/f


def decompose(row,c,p,a):
    background,event,excess=row
    return background-c,a*(event-p),excess-a*event


def ratios(y,j,f):
    return [components(D(v),D(b),D(t)) for v,b,t in zip(y.tolist(),j.tolist(),f.tolist())]


def centers(z,n):
    sums=[sum((D(x)/k for x,k in zip(t,n)),ZERO) for t in zip(*z)]
    d=sum(DEN//k for k in n)
    assert d%DEN==0
    c,p,v=(a/(d//DEN) for a in sums)
    return c,p,v/p if p else ZERO,c+v


def slopes(z,x,n,center,k):
    c,p,a,m=center
    moments=[ZERO]*5
    hessian=D(22)
    for row,t,u in zip(z,x,n):
        v=D(t)/U
        wt=v/u
        hessian+=wt*v
        for l,h in enumerate(decompose(row,c,p,a)):
            moments[l]-=wt*h/m
        moments[3]-=wt*(row[0]+row[2]-m)/m
        moments[4]+=wt*(row[1]-p)
    tu,tn,tm,tt,prob=[a/hessian for a in moments]
    assert abs(tt-tu-tn-tm)<=TOL
    tv=dict(l=tn,s=tm,w=tu)[k]
    return tu,tn,tm,tt,prob if k=='l' else ZERO,tv


def fit(history,k,release):
    info,counts,enough,_=r.profile(history[:6] if history else None,k)
    good=False
    rank=0
    b=()
    sigma=ZERO
    center=(ZERO,)*4
    coef=(ZERO,)*6
    if counts.sum():
        s,v,i,rows,y,j,f=history
        use=r.observed(rows,k)
        w=r.design(rows,k,True)
        _,ix,den=np.unique(s[use],return_inverse=True,return_counts=True)
        n=den[ix].tolist()
        assert len(w[0])==len(n) and len(den)==info['days']
        rank,b,sigma=project(w,n)
        z=ratios(y[use],j[use],f[use])
        center=centers(z,n)
        good=bool(enough and 0<center[1]<1 and center[3]>0 and sigma>D('1e-6'))
        if good and release:
            coef=slopes(z,residual(w,b,sigma),n,center,k)
    summary=dict(days=info.pop('days'),n=counts[:,0].sum(),**info,rank=rank,sigma=float(sigma),
                 **dict(zip(('c','p','a','m'),map(float,center))),ready=int(good))
    return summary,(good,b,sigma,center,coef)


def clip(t):
    return float(max(-HALF,min(HALF,t)))


def apply(rows,k,F,model):
    good,b,sigma,center,coef=model
    c,p,a,m=center
    tu,tn,tm,tt,tp,tv=coef
    use=r.observed(rows,k)&good
    ready=use.ravel()
    f=F.copy()
    f[use]*=float(m)
    x=np.zeros(use.shape,dtype='i8')
    if good:
        w=r.design(rows.reshape(-1,32),k,True)
        x[use]=residual(w,b,sigma)
    xx=[D(t)/U for t in x[use].tolist()]
    rule=k.upper()+'_'
    forecasts={rule+'F0':f}
    for letter,t in zip('TVO',(tt,tv,tt-tv)):
        delta=np.zeros_like(f)
        delta[use]=[clip(t*v) for v in xx]
        forecasts[rule+letter]=f/(1+delta)
        if letter=='V':
            focus=delta
    prob={}
    if k=='l':
        old=np.full(F.shape,.5)
        old[use]=float(p)
        new=old.copy()
        new[use]=[float(min(ONE,max(ZERO,p+tp*v))) for v in xx]
        prob=dict(B0=old,B1=new)
    params=dict(zip(('tU','tN','tM','tT','tp','tV'),map(float,coef)))
    params.update(sign=int(np.sign(float(tv))!=np.sign(float(tt))),cap=int((abs(focus)==.5).sum()),
                  active=int(ready.sum()))
    return forecasts,prob,params,(use,f,x,focus)


def brier(y,j,prob):
    ok=y>0
    event=j>0
    label=prob>.5
    def avg(value):
        return (np.where(ok,value,0).sum(0)/ok.sum(0)).mean()
    return dict(brier=avg((prob-event)**2),mean=avg(prob),freq=avg(event),
                false=avg(label&~event),miss=avg(~label&event))


def effects(y,j,v,F,side,center):
    use,f,x,b=side
    c,p,a,m=center
    obs=y>0
    sel=obs&use
    byday=dict.fromkeys(np.unique(v[obs]),ZERO)
    weight=[ONE/(17*n) for n in obs.sum(0).tolist()]
    total=[ZERO]*5
    buckets=[[0,0,ZERO,ZERO,ZERO] for _ in range(2)]
    rows=ratios(y[sel],j[sel],F[sel])
    i,t=np.where(sel)
    for u,h,row in zip(i,t,rows):
        delta=D(float(b[u,h]))
        z=D(int(x[u,h]))/U
        q=weight[h]
        linear=delta*(ONE-D(float(y[u,h]))/D(float(f[u,h])))
        cost=delta-(ONE+delta).ln()
        gain=linear-cost
        byday[v[u,h]]+=q*gain
        for l,g in enumerate(decompose(row,c,p,a)):
            total[l]+=q*z*g/m
        total[3]+=q*linear
        total[4]+=q*cost
        if (delta<0)==bool(row[1]):
            continue
        slot=buckets[row[1]]
        slot[0]+=1
        slot[1]+=int(gain<0)
        slot[2]+=q
        slot[3]+=q*gain
        slot[4]+=q*min(ZERO,gain)
    gain=total[3]-total[4]
    assert abs(gain-sum(byday.values(),ZERO))<TOL
    eps=D('1e-12')
    direction=int(gain>eps)-int(gain<-eps)
    out=dict(zip(('U','N','M','linear','cost'),map(float,total)))
    out.update(gain=float(gain),dates=len(byday),win=sum(a>eps for a in byday.values()),
               flips=sum(direction*(gain-a)<-eps for a in byday.values()))
    for prefix,slot in zip(('false','miss'),buckets):
        for k,t in zip(('n','bad','mass','gain','negative'),slot):
            out[prefix+'_'+k]=float(t) if isinstance(t,D) else t
    return out

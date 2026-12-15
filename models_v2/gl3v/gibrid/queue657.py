"""K660. Out-of-block transport of conditional relative errors over 51 tasks."""
import numpy as np
from .queue636 import admissible
from .cache621 import PARENTS
from .queue640 import split as decompose

H = (1,5,22)
MODES = 'RKAVCDZHIL'
N = 17
GROUPS = (slice(7),slice(7,11),slice(11,15))


def psi(x):
    return np.stack((x,x*x),axis=-1)/np.sqrt(2.)


def product(a,b):
    return (psi(a)[...,None]*psi(b)[...,None,:]).reshape(a.shape+(4,))


def features(base):
    def stack(name):
        x=np.stack([base[h][name] for h in H])
        if not (x>0.).all() or not np.isfinite(x).all() or x.shape[2:]!=(17,):
            raise ValueError('input')
        return x
    xp=stack('XP')
    u=np.tanh(np.log(stack('T')/xp))
    v=np.tanh(np.log(stack('B')/xp))
    z=np.broadcast_to(np.tanh(np.log(xp[2]/xp[0])),xp.shape)
    w=(u-v)/2.
    a=np.concatenate((np.ones(xp.shape+(1,)),psi(u),psi(v),psi(z)),axis=-1)/2.
    return np.concatenate((np.stack((u,v,z,w),axis=-1),a,product(u,v),product(w,z)),axis=-1)


def design(raw,mode):
    x=raw[...,4:].copy()
    if mode=='K':
        x[...,1:]=0.
    if mode=='A':
        x[...,7:]=0.
    if mode=='V':
        x[...,7:11]=0.
    if mode in 'CDZ':
        x[...,11:]=0.
    if mode=='D':
        x[...,11:13]=psi(raw[...,3])
    if mode=='Z':
        x[...,5:7]=0.
    if mode not in MODES:
        raise ValueError(mode)
    return x/np.sqrt(3.)


def sample(names,days,raw,base,labels):
    y,v=[np.stack(z) for z in zip(*labels)]
    good=admissible(names,y,v)
    k,j,i=np.nonzero(good)
    s=days[j]
    tp=v[good]
    if (tp<=s).any() or (tp>days[-1]).any():
        raise ValueError('block leakage')
    f=np.stack([base[h]['XP'] for h in H])[good]
    return (k,i,s,tp,y[good]/f-1.,raw[good])


def merge(history,cut):
    if not history:
        return None
    k,i,s,v,e,x=[np.concatenate(z) for z in zip(*history)]
    if (v>=cut).any() or (s>=cut).any():
        raise ValueError('unmatured')
    weights=np.zeros(len(v))
    counts=[]
    for a in range(3):
        q=k==a
        z,j,m=np.unique(s[q],return_inverse=True,return_counts=True)
        counts.append(len(z))
        if len(z):
            weights[q]=1./(3*len(z)*m[j])
    return k,i,s,v,e,x,weights,min(counts)


def kernel(mode):
    h,i=np.divmod(np.arange(51),17)
    same_h=h[:,None]==h
    same_i=((i+(mode=='L'))%17)[:,None]==i
    return ((1.+same_h)*(1.+same_i)/4.
            * (same_h if mode=='H' else 1.) * (same_i if mode=='I' else 1.))


def fit(history,cut,score=True):
    data=merge(history,cut)
    raw=np.zeros((51,15))
    coeff={m:raw.copy() for m in MODES}
    n=np.zeros(51,int)
    mass=np.zeros(51)
    last=np.full(51,np.datetime64('NaT','D'))
    info=dict(N=0,t=0.,abs_e=0.,norm2=0.,price=0.,gain=0.,active=0)
    for m in MODES:
        info.update({'rms'+m:0.,'cos'+m:0.})
    for j in range(3):
        info['step'+str(j)]=0.
    if data is not None:
        k,i,s,v,e,x,p,Nday=data
        ids=k*N+i
        n=np.bincount(ids,minlength=51)
        mass=np.bincount(ids,weights=p,minlength=51)
        for j in np.flatnonzero(n):
            last[j]=v[ids==j].max()
        info['N']=Nday
        if Nday>=22 and n.min()>0:
            np.testing.assert_allclose(p.sum(),1.,atol=1.e-14)
            ab=np.sum(p*abs(e))
            t=1./(5*(1.+22./Nday+ab))
            info.update(t=t,abs_e=ab)
            for m in MODES:
                feat=design(x,m)
                mu=np.zeros_like(raw)
                np.add.at(mu,ids,feat*(p*e)[:,None])
                co=np.einsum('ij,jk->ik',kernel(m),mu)
                coeff[m]=co
                term=co[ids]*feat
                b=term.sum(axis=1)
                rms=np.sqrt(np.sum(p*b*b))
                if m=='R':
                    raw,ref,scale=mu,b,rms
                    norm2=np.sum(mu*co)
                    d=-t*b
                    if np.max(abs(d))>.200000000001:
                        raise ValueError('bound')
                    if score:
                        price=np.sum(p*(d-np.log1p(d)))
                        gain=t*norm2-price
                        np.testing.assert_allclose(gain,np.sum(p*(np.log1p(d)-(1+e)*d)),atol=1.e-13)
                        if gain+1.e-13<(t-25*t*t/32.)*norm2:
                            raise ValueError('bound on P')
                        info.update(norm2=norm2,price=price,gain=gain)
                    for j,part in enumerate(GROUPS):
                        size=np.sqrt(np.sum(p*term[:,part].sum(axis=1)**2))
                        info['step'+str(j)]=t*size
                info['rms'+m]=rms
                info['cos'+m]=np.sum(p*ref*b)/(scale*rms) if scale*rms else 0.
            good=min(info['step'+str(j)]/t for j in range(3))>1.e-12
            info['active']=int(good and all(abs(info['cos'+m])<1.-1.e-12 for m in MODES[1:]))
    moments=[dict(index=j%N,h=H[j//N],mass=mass[j],count=n[j],last=str(last[j]),
                  **{'x'+str(l):v for l,v in enumerate(row)}) for j,row in enumerate(raw)]
    return coeff,info,moments


def apply(raw,base,coeff,t):
    result={h:dict(base[h]) for h in H}
    for m in MODES:
        term=t*coeff[m].reshape(3,1,17,15)*design(raw,m)
        d=-term.sum(axis=-1)
        if not np.isfinite(d).all() or np.max(abs(d))>.200000000001:
            raise ValueError('bound on Q')
        if m=='R':
            parts=np.stack([term[...,part].sum(axis=-1) for part in GROUPS],axis=-1)
        for j,h in enumerate(H):
            result[h][m]=base[h]['XP']/(1.+d[j])
    return result,parts


def split(y,pred):
    aliases={'XP':pred['XP'],**{s+'R':pred['R'] for s in 'HAD'}}
    return dict(next(decompose(y,aliases)),signal='R')


def transport(y,pred,parts,names):
    ok=y>0.
    e=np.where(ok,y/pred['XP']-1.,0.)
    d=-parts.sum(axis=-1)
    w=ok/(17.*ok.sum(axis=0))
    paid=(w*(d-np.log1p(d))).sum(axis=0)
    lin=np.sum((w*e)[...,None]*parts,axis=0)
    for ticker,(a,b,c),cost in zip(names,lin,paid):
        yield dict(ticker=ticker,a=a,b=b,c=c,cost=cost,gain=a+b+c-cost)

"""K661. Contrast kernels for name, horizon and their interaction."""
import numpy as np
from .queue657 import H,N,features,sample,merge,design,kernel,PARENTS,admissible
from .queue645 import split

CHANNELS='SVA'
MODES=('G','F')+tuple(s+m for s in CHANNELS for m in 'REKDL')


def matrix(m):
    if m=='G':
        return np.ones((51,51))
    if m=='F':
        return kernel('R')
    h,i=np.divmod(np.arange(51),17)
    same=h[:,None]==h
    peer=(i+(m=='AL'))[:,None]%17==i
    u,w=peer-1./17,same-1./3
    if m[0]=='S':
        return u*same if m=='SL' else u
    if m[0]=='V':
        return w*peer if m=='VL' else w
    if m[0]=='A':
        return u*w
    raise ValueError('kernel')


def center(v,p,e):
    days,ids,n=np.unique(v,return_inverse=True,return_counts=True)
    mass=np.bincount(ids,weights=p)
    mean=np.bincount(ids,weights=p*e)/mass
    avg=mean[ids]
    avg[n[ids]==1]=e[n[ids]==1]
    ec=e-avg
    np.testing.assert_allclose(np.bincount(ids,weights=p*ec),0.,atol=1.e-13)
    rows=[dict(v=str(t),n=count,mass=q,mean=a) for t,count,q,a in zip(days,n,mass,mean)]
    return ec,rows


def fit(history,cut,score=True):
    data=merge(history,cut)
    raw=np.zeros((51,15))
    centered=raw.copy()
    coeff={m:raw.copy() for m in MODES}
    n=np.zeros(51,int)
    mass=np.zeros(51)
    last=np.full(51,np.datetime64('NaT','D'))
    info=dict(N=0,t=0.,abs_e=0.,abs_c=0.,active=0)
    dates=[]
    for m in MODES:
        info.update({'rms'+m:0.,'cos'+m:0.})
        if m[-1] in 'RE':
            for key in ('norm2','price','linear','gain'):
                info[key+m]=0.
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
            ec,dates=center(v,p,e)
            ab=np.sum(p*abs(e))
            ac=np.sum(p*abs(ec))
            t=1./(5*(1.+22./Nday+max(ab,ac)))
            info.update(t=t,abs_e=ab,abs_c=ac)
            feat=design(x,'R')
            for vec,q in ((raw,e),(centered,ec)):
                np.add.at(vec,ids,feat*(p*q)[:,None])
            series={}
            for m in MODES:
                target=m[-1]=='E'
                q=ec if target else e
                mu=centered if target else raw
                co=np.einsum('ij,jk->ik',matrix(m),mu)
                if m[-1]=='K':
                    co[:,1:]=0.
                if m[-1]=='D':
                    co[:,0]=0.
                coeff[m]=co
                b=np.einsum('ij,ij->i',co[ids],feat)
                series[m]=b
                d=-t*b
                if np.max(abs(d))>.200000000001:
                    raise ValueError('bound')
                info['rms'+m]=np.sqrt(np.sum(p*d*d))
                if score and m[-1] in 'RE':
                    norm2=np.sum(mu*co)
                    price=np.sum(p*(d-np.log1p(d)))
                    linear=t*np.sum(p*e*b)
                    gain=linear-price
                    np.testing.assert_allclose(linear,t*(norm2+np.sum(p*(e-q)*b)),atol=1.e-13)
                    np.testing.assert_allclose(np.sum(p*q*b),norm2,atol=1.e-13)
                    if not target and gain+1.e-13<(t-25*t*t/32.)*norm2:
                        raise ValueError('bound on P')
                    info.update({'norm2'+m:norm2,'linear'+m:linear,'price'+m:price,'gain'+m:gain})
            for m in MODES:
                parent=m[0]+'R' if len(m)==2 else 'SR'
                div=info['rms'+m]*info['rms'+parent]
                info['cos'+m]=t*t*np.sum(p*series[parent]*series[m])/div if div else 0.
            good=True
            for key in CHANNELS:
                ref=series[key+'R']
                np.testing.assert_allclose(ref,series[key+'K']+series[key+'D'],atol=1.e-13)
                scale=info['rms'+key+'R']/t
                good &= scale>1.e-12
                for m in ('G','F',*(key+z for z in 'EKDL')):
                    other=info['rms'+m]/t
                    c=np.sum(p*ref*series[m])/(scale*other) if scale*other else 0.
                    info['check'+key+m]=c
                    good &= abs(c)<1.-1.e-12
            info['active']=int(good)
    moments=[dict(index=j%N,h=H[j//N],mass=mass[j],count=n[j],last=str(last[j]),
                  **{'x'+str(l):v for l,v in enumerate(row)},
                  **{'c'+str(l):v for l,v in enumerate(centered[j])}) for j,row in enumerate(raw)]
    return coeff,info,moments,dates


def apply(raw,base,coeff,t):
    result={h:dict(base[h]) for h in H}
    parts={}
    x=design(raw,'R')
    for m in MODES:
        d=-t*np.sum(coeff[m].reshape(3,1,17,15)*x,axis=-1)
        if not np.isfinite(d).all() or np.max(abs(d))>.200000000001:
            raise ValueError('bound on Q')
        parts[m]=d
        for j,h in enumerate(H):
            result[h][m]=base[h]['XP']/(1.+d[j])
    for key in CHANNELS:
        np.testing.assert_allclose(parts[key+'R'],parts[key+'K']+parts[key+'D'],atol=1.e-13)
    return result,parts


def transport(y,pred,parts,names,j,key):
    ok=y>0.
    e=np.where(ok,y/pred['XP']-1.,0.)
    w=ok/(17.*ok.sum(axis=0))
    k,d,a,r=[parts[key+m][j] for m in 'KDER']
    cost=(w*(r-np.log1p(r))).sum(axis=0)
    price=(w*(a-np.log1p(a))).sum(axis=0)
    values=[(-w*e*u).sum(axis=0) for u in (k,d,a)]
    for name,l,z,c,g,h in zip(names,*values,cost,price):
        yield dict(signal=key+'R',ticker=name,k=l,d=z,e=c,cost=g,costE=h,gain=l+z-g,gainE=c-h)

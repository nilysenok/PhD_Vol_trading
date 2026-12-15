"""K767. Three-equation reduction of the 51-task Newton model."""
from decimal import Decimal as D
import numpy as np
from . import queue758 as w,queue746 as prev,queue763 as z

ZERO=D(0)
ONE=D(1)
U=D(10**12)
HALF=D('.5')
H=(1,5,22)
RULES='JPGHNSM'


def all_rows(history):
    if not history:
        return None
    return tuple(map(np.concatenate,zip(*history)))


def meta(archive,cut,j,strict):
    if archive is None:
        return prev.support([],cut)
    s,v,ok=archive[:3]
    mask=ok.all(-1) if strict else ok[...,j]
    day,i=np.where(mask)
    return prev.support([(s[day],v[...,j][mask],i)],cut)


def support(archive,cut):
    result=[]
    ready=True
    for j,h in enumerate(H):
        full=meta(archive,cut,j,False)
        common=meta(archive,cut,j,True)
        partial={'m'+k:v for k,v in common.items()}
        for p,key in enumerate(z.KEYS):
            days=names=low=0
            if archive is not None:
                s,v,ok,x=archive[:4]
                nz=ok.all(-1)&(x[...,p]!=0)
                days=nz.any(1).sum()
                counts=nz.sum(0)
                names=(counts>0).sum()
                low=counts.min()
            ready=ready and days>=22 and names==17
            result.append(dict(h=h,signal=key,**full,**partial,old_days=days,old_names=names,old_min=low))
    return result,bool(ready)


def weights(ok,common):
    valid=(ok&ok.all(-1,keepdims=True)) if common else ok
    n=valid.sum(1)
    count=(n>0).sum(1)
    day,i,h=np.where(valid)
    return (day,i,h),(count[day]*n[day,h]).tolist(),int((count>0).sum())


def zeros(shape=(17,3)):
    return np.full(shape,ZERO,dtype=object)


def moments(archive,common):
    s,v,ok,x,y,xp=archive
    idx,denom,days=weights(ok,common)
    ratio=[(ONE-D(a)/D(b))/n for a,b,n in zip(y[idx].tolist(),xp[idx].tolist(),denom)]
    data=x[idx[0],idx[1]]
    out=[]
    for j in (range(0,6,2) if common else range(6)):
        a,b=zeros(),zeros()
        for v,r,n,i,h in zip(data[:,j].tolist(),ratio,denom,idx[1].tolist(),idx[2].tolist()):
            if v:
                a[i,h]+=v*r
                b[i,h]+=D(v*v)/n
        scale=(b.sum()/days).sqrt() if days else ZERO
        if scale:
            a=a/scale
            b=b/(scale*scale)
            assert abs(b.sum()-days)<D('1e-40')
        out.append((scale/U,a,b))
    return out


def check(a,b,t,cut):
    d=a-b*t
    shared=d.sum(0)
    indiv=d.sum(1)[:,None]
    rhs={'J':d+d.sum()+shared+indiv,'H':2*(d+shared),'N':2*(d+indiv)}[cut]
    assert np.max(np.abs(22*t-rhs))<=D('1e-35')
    return t


def pooled(a,b):
    # A personal effect is the sum of its local deviations. Eliminate
    # those 17 equations, then solve only for the three common terms.
    w=a/(22+b)
    v=b/(22+b)
    c=w.sum(1)/(ONE+v.sum(1))
    u=v/(ONE+v.sum(1)[:,None])
    rhs=w.sum(0)-v.T@c
    system=np.diag(v.sum(0))-v.T@u
    system=system+system.sum(0)+np.eye(3,dtype=int)
    rhs=rhs+rhs.sum()
    for j in range(3):
        q=system[j,j]
        assert q!=0
        system[j]=system[j]/q
        rhs[j]/=q
        for k in range(3):
            if k!=j:
                factor=system[k,j]
                system[k]-=factor*system[j]
                rhs[k]-=factor*rhs[j]
    base=rhs+(c-u@rhs)[:,None]
    return check(a,b,w+(ONE-v)*base,'J')


def separate(a,b,axis):
    s=(a/(11+b)).sum(axis=axis,keepdims=True)/(ONE+(b/(11+b)).sum(axis=axis,keepdims=True))
    return check(a,b,(a+11*s)/(11+b),'HN'[axis])


def fit(archive,ready):
    if ready:
        regular,common=moments(archive,False),moments(archive,True)
    else:
        regular=common=[(ZERO,zeros(),zeros())]*6
    result={}
    for j,key in enumerate('XVR'):
        z0,z1,zm=regular[2*j],regular[2*j+1],common[j]
        sigma,a,b=z0
        joint=pooled(a,b)
        single=a.sum(0)/(22+b.sum(0))
        slopes=[joint,pooled(*z1[1:]),np.tile(single,(17,1)),separate(a,b,0),
                separate(a,b,1),np.roll(joint,1,axis=0),pooled(*zm[1:])]
        result[key]=([z0,z1,zm],dict(zip(RULES,slopes)))
    return result


def actions(x,model,j):
    result={}
    for p,(key,(stats,methods)) in enumerate(model.items()):
        for suffix,t in methods.items():
            scale=stats[{'P':1,'M':2}.get(suffix,0)][0]
            col=x[...,2*p+int(suffix=='P')]
            b=np.zeros(col.shape)
            if scale:
                factor=t[:,j]/(scale*U)
                for k,values in enumerate(col.tolist()):
                    b[k]=[float(min(HALF,max(-HALF,d*v))) for v,d in zip(values,factor)]
            result[key+"_"+suffix]=b
    return result


def effects(y,v,xp,adjust):
    for row in prev.effects(y,v,xp,adjust):
        key=row['rule']
        parts=(0.,)*4
        if key.endswith('J'):
            a={key[0]+suffix+'0':adjust[key[0]+"_"+j] for suffix,j in zip('ISG','JSG')}
            parts=w.parts(y,xp,a,key[0])
        row.update(zip(('route','logpart','benefit','harm'),parts))
        row['cap']=int((np.abs(adjust[key])==.5).sum())
        yield row

"""K778. Geometry of phase contrasts and support of signed observations."""
from mpmath import mp
import numpy as np
from . import pair591 as p,queue774 as x
from .queue759 import UNIT as U,even,project


def design(rows,k,strong):
    z=rows[rows[:,0]==1]
    if not len(z):
        return []
    def ratio(seq):
        return [even(a*U,50) for a in seq.tolist()]
    s=z[:,45:49].sum(1)
    z0,z1,z2,z3=z[:,45:49].T
    assert np.array_equal(z[:,52],4*z0-s)
    assert np.array_equal(z[:,53],3*z1+z0-s)
    assert np.array_equal(z[:,54],s-z[:,51])
    w=[[U]*len(z),ratio(z[:,1]),ratio(z[:,4:43:10].sum(1)),ratio(z[:,7:43:10].sum(1)),
       z[:,43].tolist(),z[:,50].tolist(),s.tolist()]
    if k=='b':
        w.append(z0.tolist())
    if strong:
        w.extend(z[:,j].tolist() for i in [10,12] for j in range(i,43,10))
        if k=='b':
            w.append((2*z2-z1-z3).tolist())
    if strong==2:
        w.append(z[:,dict(a=45,b=46,c=51)[k]].tolist())
    return w+[z[:,dict(a=52,b=53,c=54)[k]].tolist()]


def geometry(rows,k,strong):
    w=design(rows,k,strong)
    if not w:
        return dict(n=0,rank=0,without=0,raw=0.,rms=0.)
    rank,without,rms=next(project([[a*U for a in col] for col in w],[len(w)-1]))
    n=len(w[-1])
    raw=float(mp.sqrt(mp.mpf(sum(t*t for t in w[-1]))/n)/U)
    return dict(n=n,rank=rank,without=without,raw=raw,rms=rms)


def targets(frame,s,names,h,rows):
    y,v=p.labels(frame,s,names,h)
    parts=np.zeros((*y.shape,7),dtype='<i8')
    for i,name in enumerate(names):
        g=frame[frame.ticker==name]
        d=g.date.to_numpy('datetime64[D]')
        ix=d.searchsorted(s)
        use=(ix+h<len(d))&(s==d[ix.clip(max=len(d)-1)])
        pos=ix[use]+h
        assert np.array_equal(use,~np.isnat(v[:,i]))
        assert np.array_equal(d[pos],v[use,i])
        assert np.array_equal(g.rv.to_numpy()[pos],y[use,i])
        parts[use,i]=rows[g.index[pos],43:50]
    assert np.all(parts>=0) and np.array_equal(parts.sum(2),np.where(y>0,U,0))
    return y,v,parts


def sample(s,y,v,z,xp,parts,mask):
    d,i=np.where(mask)
    ratio=y[mask]/xp[mask]
    assert np.isfinite(ratio).all() and (ratio>0).all()
    return s[d],v[mask],i,z[mask][:,[0,52,53,54]],ratio,parts[mask]


def signs(data,k):
    result={}
    general=strict=True
    for side,sign in [('p',1),('n',-1)]:
        days=names=low=0
        if data:
            s,v,i,z,ratio,parts=data
            mask=(z[:,0]==1)&(sign*z[:,1+x.KEYS.index(k)]>0)
            n=np.bincount(i[mask],minlength=17)
            days=len(np.unique(s[mask]))
            names=(n>0).sum()
            low=n.min()
        result.update({side+'_days':days,side+'_names':names,side+'_min':low})
        general&=days>=2 and names>=9
        strict&=low>0
    return result,general,strict


def profile(data,names):
    for j,name in enumerate(names):
        z=np.empty((0,4))
        ratio=np.empty(0)
        parts=np.empty((0,7))
        if data:
            use=data[2]==j
            z,ratio,parts=(a[use] for a in data[3:])
        tail=ratio>2
        ready=z[:,0]==1
        rec=dict(ticker=name,n=len(z),ready=ready.sum(),tail=tail.sum())
        for col,k in enumerate(x.KEYS,1):
            rec[k+'p']=(ready&(z[:,col]>0)).sum()
            rec[k+'n']=(ready&(z[:,col]<0)).sum()
        for key,m in [('r',ratio>0),('t',tail)]:
            rec[key]=ratio[m].sum()
            vals=(ratio[m,None]*(parts[m]/U)).sum(0)
            assert abs(sum(vals)-rec[key])<=1.e-12*max(1.,rec[key])
            rec.update({key+str(b):a for b,a in enumerate(vals)})
        yield rec

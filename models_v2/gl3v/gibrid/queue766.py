"""K769. No scored forecasts. Distinguish total and partial risk support."""
import numpy as np
from mpmath import mp
from .queue759 import UNIT as U,even
from .queue759 import project
from . import pair591 as p,queue765 as angles


def observed(x,k):
    return {'l':x[...,0]>0,'s':x[...,2]>=9,'w':x[...,1]==1}[k]


def design(rows,k,strong):
    z=rows[observed(rows,k)]
    if not len(z):
        return []
    x=dict(zip(angles.NAMES,z.T.tolist()))
    ratios=lambda seq,d:[even(t*U,n) for t,n in zip(seq,d)]
    w=[[U]*len(z),ratios(x['n'],[24]*len(z)),ratios(x['double'],x['n']),
       ratios(x['single'],x['n']),x['c'],x['concentration']]
    if k=='w':
        w.extend([x['w'],x['z'],[even(a*b,U) for a,b in zip(x['w'],x['z'])]])
    if k=='s':
        w.extend([x['z'],ratios(x['m'],[16]*len(z)),x['peer'],x['se'],x['se12']])
    if strong:
        keys={'l':['a_c','a_z','a_concentration'],'s':['s12','sc','sc12'],'w':['a_w','a_z','a_cov']}
        w.extend(x[j] for j in keys[k])
    return w+[x[{'l':'z','s':'s','w':'cov'}[k]]]


def geometry(rows,k,strong):
    w=design(rows,k,strong)
    if not w:
        return dict(n=0,rank=0,without=0,raw=0.,rms=0.)
    rank,without,rms=next(project([[a*U for a in col] for col in w],[len(w)-1]))
    n=len(w[-1])
    raw=float(mp.sqrt(mp.mpf(sum(t*t for t in w[-1]))/n)/U)
    return dict(n=n,rank=rank,without=without,raw=raw,rms=rms)


def check(y,v,j,t):
    ok=~np.isnat(v)
    if not np.array_equal(v.view('i8'),t.view('i8')):
        raise ValueError('jump calendar')
    if not np.array_equal(ok,np.isfinite(y)) or not np.array_equal(ok,np.isfinite(j)):
        raise ValueError('missing target')
    if ((j[ok]<0)|(j[ok]>y[ok])).any():
        raise ValueError('bounds')


def targets(frame,s,names,h):
    y,v=p.labels(frame,s,names,h)
    j,t=p.labels(frame[['ticker','date','jump']].rename(columns={'jump':'rv'}),s,names,h)
    check(y,v,j,t)
    for i,name in enumerate(names):
        rows=frame[frame.ticker==name]
        d=rows.date.to_numpy('datetime64[D]')
        ix=d.searchsorted(s)
        use=(ix+h<len(d))&(s==d[ix.clip(max=len(d)-1)])
        pos=ix[use]+h
        assert np.array_equal(use,~np.isnat(v[:,i]))
        assert np.array_equal(d[pos],v[use,i])
        assert np.array_equal(rows.jump.to_numpy()[pos],j[use,i])
        assert np.array_equal(rows.rv.to_numpy()[pos],y[use,i])
    return y,v,j


def sample(s,y,v,j,x,ok):
    d,i=np.where(ok)
    return s[d],v[ok],i,x[ok],y[ok],j[ok]


def profile(data,k):
    result=np.zeros((17,4),dtype='i8')
    counts=dict(days=0,names=0,zero=0,positive=0,ordinary=0)
    if data:
        s,v,i,x,y,j=data
        present=observed(x,k)
        counts.update(days=len(np.unique(s[present])),names=len(np.unique(i[present])))
        for l,(name,mask) in enumerate([('all',present),('zero',j==0),('positive',j>0),('ordinary',y>j)]):
            use=mask&present
            result[:,l]=np.bincount(i[use],minlength=17)
            if l:
                counts[name]=len(np.unique(v[use]))
        assert np.array_equal(result[:,0],result[:,1]+result[:,2])
    ready=counts['days']>=22 and counts['names']>=9 and min(counts[j] for j in ('zero','positive','ordinary'))>=2
    return counts,result,bool(ready),bool(result.min()>0)

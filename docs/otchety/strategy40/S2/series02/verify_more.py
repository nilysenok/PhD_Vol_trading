"""Independent decision reconstruction for the later second series."""
import numpy as np
import pandas as pd
from k12dev import NAMES
from .verify import gaps,history
from check_signals import robust


def verify119(p,sig):
    raw=gaps(p)&(p.close[p.first:,:,1]<p.close[p.first:,:,0])
    x=np.log(p.close[p.first:,:,0]/p.close[p.first-1:-1,:,51])
    raw&=(np.isfinite(x).sum(1)>=11)[:,None]
    groups=['SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM']
    b=np.zeros_like(raw)
    t=np.zeros_like(raw)
    w=np.ones_like(x)
    for d in np.flatnonzero(raw.any(1)):
        z=pd.Series(x[d]).dropna()
        wide=(z<0).mean()>=2/3
        ids=sorted(np.flatnonzero(raw[d]),key=lambda j:x[d,j])
        for j in ids:
            b[d,j]=z[j]<z.drop(j).quantile(.25)
            if wide:
                t[d,j]=bool(ids.index(j)%2)
                for group in groups:
                    if NAMES[j] in group.split():
                        w[d,j]=1/sum(NAMES[i] in group.split() for i in ids)
    for k in 'ABCD':
        assert np.array_equal(sig[k+'signal'],raw)
        assert np.array_equal(sig[k+'accept'],b if k=='B' else raw)
    assert np.array_equal(sig['Aanchor'],t)
    assert np.array_equal(sig['Cweight'][raw],w[raw])


def verify120(p,sig):
    ref=pd.DataFrame(p.close[:,:,51]).shift().to_numpy()
    g=p.close[:,:,0]
    m=p.close[:,:,9]
    a,b,c,d=[np.log(p.close[:,:,t]/ref) for t in (9,18,36,0)]
    base=(robust(d)>0)&(d < -2*robust(d))
    late=(robust(a)>0)&(a < -2*robust(a))
    raw=base&(p.close[:,:,1]<g)
    tests=[late&(robust(d)>0)&(d>=-2*robust(d)),base&(m>g)&(b<d)&(robust(b)>0),
           raw&(c<d)&(robust(c)>0),raw]
    for k,v in zip('ABCD',tests):
        for attr in ('signal','accept'):
            assert np.array_equal(v[p.first:],sig[k+attr])


def verify121(p,sig):
    raw=history(p)
    x=np.log(p.close[1:,:,51]/p.close[:-1,:,51])
    d=raw['A'][p.first-1:-1]
    g=raw['D'][p.first-1:-1]&gaps(p)
    days=pd.Series(p.calendar).diff().dt.days.to_numpy()[p.first:,None]
    calm=(abs(x)<=robust(x))[p.first-2:-1]
    incomplete=~np.isfinite(p.close[p.first:,:,0]).all(1,keepdims=True)
    for k,mask,yes in [('A',d,days>=3),('B',g,(days>=3)&calm),('C',g,(days>=3)&incomplete),
                       ('D',d,d),('T',g,g)]:
        assert np.array_equal(mask,sig[k+'signal'])
        assert np.array_equal(mask&yes,sig[k+'accept'])


def verify122(p,sig):
    ref=pd.DataFrame(p.close[:,:,51]).shift()
    g=p.close[:,:,0]
    x=pd.DataFrame(np.log(g/ref.to_numpy()))
    f=p.close[:,:,1]
    d=gaps(p)&(f<g)[p.first:]
    a=np.isfinite(p.close[p.first-1:-1,:,1:52]).all(2)&np.isfinite(p.close[p.first:,:,1:4]).all(2)
    r=np.log(p.close[:,:,3]/p.open[:,:,1])
    r[~np.isfinite(p.close[:,:,1:4]).all(2)]=np.nan
    s=robust(r)
    b=x.isna().to_numpy()&(s>0)&(r < -2*s)
    h=np.full_like(r,np.nan)
    for j in range(17):
        v=x.drop(columns=j)
        h[:,j]=x[j]-v.median(axis=1).where(v.count(axis=1)>=10)
    m=pd.Series(p.market[:,51,3]).shift().isna()|pd.Series(p.market[:,1,3]).isna()
    t=robust(h)
    c=m.to_numpy()[:,None]&(h < -2*t)&(t>0)&(x.to_numpy()<0)&(f<g)
    for k,e in zip('ABCD',[d&a,b[p.first:],c[p.first:],d]):
        assert np.array_equal(e,sig[k+'accept'])
        assert np.array_equal(d if k=='A' else e,sig[k+'signal'])

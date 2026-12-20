"""Reconcile evening turnover and duration at each actual price."""
import numpy as np
from statistics import median
from .verify_late import pressure
from .verify_filters import verify


def verify323(p,sig):
    raw=pressure(p,49,51)
    allow={k:np.zeros_like(raw) for k in 'ABC'}
    high=set()
    for d,j in zip(*np.where(raw)):
        if d<p.first:
            continue
        def total(i,a,h):
            x=p.close[i,j,a:h+1]
            if np.isfinite(x).all():
                return (p.low[i,j,a:h+1]*p.volume[i,j,a:h+1]).sum()
            return np.nan
        def reference(a,h,n=20):
            values=[total(i,a,h) for i in range(d-2*n,d)]
            y=[v for v in values if np.isfinite(v)]
            return median(y[-n:]) if len(y)>=n else np.nan
        t=total(d,49,50)
        m=reference(49,50)
        if not (t>0 and m>0):
            raw[d,j]=False
            continue
        allow['A'][d,j]=t<m and total(d,1,48)>=reference(1,48)
        w=total(d,47,48)
        strike=-np.log(p.close[d,j,50]/p.open[d,j,49])
        prior=-np.log(p.close[d,j,48]/p.open[d,j,47])
        allow['B'][d,j]=t<m and w>0 and 0<prior/w<strike/t
        allow['C'][d,j]=(reference(49,50,5)<m and total(d,50,50)>reference(50,50)
                          and total(d,50,50)>total(d,49,49))
        if t>=m and not allow['C'][d,j]:
            high.add((d-p.first,j))
    entry=verify(p,sig,raw,allow)
    previous=p.prove_pairs
    def prove(b,v,cfg):
        previous(b,v,cfg)
        def aggregate(x):
            z=np.zeros((3,2,3))
            for a in x:
                d,j=a['day'],a['j']
                i=d+p.first
                start=p.market[i,a['buy'],0]
                end=p.market[i+a['sell']//54,a['sell']%54,0]
                if not a['q'] or not np.isfinite(start+end):
                    continue
                loss=-10000*np.log(p.close[i,j,50]/p.open[i,j,49])
                g=2 if loss>=50 else int(loss>=25)
                z[g,int(d>=p.split)]+=[1,a['debit'],a['net']-a['debit']*(end-start)/start]
            return z
        ref=[r for r in b['U'] if (r['day'],r['j']) in high and r['q']]
        assert len(ref)==v['U']['high'] and sum(r['net'] for r in ref)/100==v['U']['high_net']
        m,w,y=aggregate(ref).transpose(2,0,1)
        for k in 'ABC':
            n,u,x=aggregate(b[k]).transpose(2,0,1)
            both=(n*m)>0
            counts=[a[both[:,j],j].sum() for a in (n,m) for j in (0,1)]
            values=np.minimum(u,w)*(x/u.clip(min=1)-y/w.clip(min=1))/100
            assert np.array_equal(counts,np.ravel(v[k]['in_both']))
            assert np.allclose(values,v[k]['bands'],atol=1.e-6,rtol=0)
            assert np.allclose(values.sum(0),v[k]['against'],atol=1.e-6,rtol=0)
    p.prove_pairs=prove
    return entry

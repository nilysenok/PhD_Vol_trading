"""Reproduce the calendar replacements and final rules without importing their implementation."""
import numpy as np
from .verify_path import check_delay
from .verify import reserve
from .verify import source184


def verify211(p,sig):
    z,s,u,_=source184(p)
    months=p.calendar.to_period('M')
    for k,h in zip('ABC','DTU'):
        a,b=np.zeros_like(u),np.zeros_like(u)
        for j in range(u.shape[1]):
            past=[]
            for d in np.flatnonzero(u[:,j])+1:
                if k=='A':
                    t=d+5
                elif k=='B' and len(past)>=5:
                    v=sorted(np.diff(past[-5:]))
                    t=d+(v[1]+v[2]+1)//2
                elif k=='C':
                    t=next((x for x in range(d+1,len(u)) if months[x]!=months[d]),len(u))
                else:
                    t=len(u)
                past.append(d)
                if t+4<len(u) and not b[t-4:t+5,j].any():
                    a[d,j]=b[t,j]=True
        for key,f in ((k,a),(h,b)):
            assert np.array_equal(f,reserve(p,f,4))
            for field in ('signal','accept'):
                assert np.array_equal(sig[key+field],f[p.first:])
            for name,val in [('reference',p.close[:,:,45]),('scale',s),('shock',z)]:
                assert np.allclose(sig[key+name],val[p.first-1:-1],atol=1.e-12,rtol=0,equal_nan=True)
            assert np.all(sig[key+'weight']==1) and np.isposinf(sig[key+'target']).all()
            assert np.all(sig[key+'anchor']==224)
    return {k:2 for k in 'ABCDTU'}


def verify212(p,sig):
    from .verify_path import sectors
    from .verify_more import capacity
    from statistics import median
    z,s,u,_=source184(p)
    groups=sectors()
    p.peer={}
    for k,h in zip('ABC','DTU'):
        events={key:np.zeros_like(u) for key in (k,h)}
        busy=set()
        for t in np.where(u.any(axis=1))[0]:
            j=min(np.where(u[t])[0],key=lambda m:z[t,m])
            g=next((group for group in groups if j in group),[])
            candidates=[v for v in range(u.shape[1]) if v!=j and z[t,v]<0]
            if k=='B':
                liquid={v:capacity(p,2,t+1,v) for v in candidates}
                rank=[(-c,v) for v,c in liquid.items() if np.isfinite(c)]
            elif not g:
                continue
            elif k=='A':
                others=[v for v in g if v!=j]
                if not all(np.isfinite(z[t,v]) for v in others):
                    continue
                m=median(z[t,others])
                rank=[(abs(z[t,v]-m),v) for v in others]
            else:
                rank=[(abs(z[t,v]-z[t,j]),v) for v in candidates if v in sum(groups,[]) and v not in g]
            if not rank:
                continue
            v=min(rank)[1]
            visits={(d,a) for d in range(t+1,t+6) for a in (v,j)}
            if visits&busy:
                continue
            busy|=visits
            events[k][t+1,j]=events[h][t+1,v]=True
            p.peer[k,t+1,j]=v
            p.peer[h,t+1,v]=j
        for key,f in events.items():
            for field in ('signal','accept'):
                assert np.array_equal(sig[key+field],f[p.first:])
            for name,val in [('reference',p.close[:,:,45]),('scale',s),('shock',z)]:
                assert np.allclose(sig[key+name],val[p.first-1:-1],atol=1.e-12,rtol=0,equal_nan=True)
            assert np.all(sig[key+'weight']==1) and np.isposinf(sig[key+'target']).all()
            assert np.all(sig[key+'anchor']==224)
    return {k:2 for k in 'ABCDTU'}


def fixed193(p,sig):
    from .verify_path import extended
    e=extended(p,sig)
    v=np.log(p.close[:,:,45]/p.market[:,45,3,None])
    for i,j in zip(*np.where(e)):
        due=56
        if p.close[i+1,j,1]<p.close[i+1,j,0]:
            mean=v[i-20:i,j].mean()
            due=next((54*a+46 for a in range(1,5) if v[i,j]<mean<=v[i+a,j]),278)
        assert all(sig[k+'anchor'][i-p.first,j]==due for k in 'ABCD')
    p.training=True
    return {k:46 for k in 'ABCD'}


def verify213(p,sig):
    from .verify_path import sectors
    years=p.days.year.values
    def weight(k,d,j,rows):
        if k=='D' or years[d]==2015:
            return 1.
        year=2015 if k=='A' else years[d]-1
        data=[r for r in rows if r['q']>0 and years[r['day']+r['sell']//54]==year]
        if k=='C':
            other=next((set(g)-{j} for g in sectors() if j in g),set())
            return float(sum(m['net'] for m in data if m['j'] in other)>0)
        own=[m for m in data if m['j']==j]
        if k=='A':
            return float(len(own)>=3)
        bill=sum(m['debit']*p.rf[m['day']+i] for m in own for i in range(1,1+m['sell']//54))
        return float(sum(m['net'] for m in own)>=bill)
    p.check_weight=weight
    return fixed193(p,sig)

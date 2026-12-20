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


def verify214(p,sig):
    from .verify_path import sectors
    from statistics import median
    dates=p.days.year.values
    membership={j:i for i,g in enumerate(sectors()) for j in g}
    before=p.close[p.first-1:-1,:,45]
    now=p.close[p.first:,:,45]
    masks={}
    for year in np.unique(dates)[1:]:
        ratios={}
        for j in range(now.shape[1]):
            prices=[(a,b) for a,b in zip(before[dates<year,j],now[dates<year,j]) if np.isfinite(a+b)]
            if prices:
                ratios[j]=sum(b<=a*.97 for a,b in prices)/len(prices)
        masks[year]={j for j in ratios if ratios[j]<=median(ratios.values())}
    def weight(k,d,j,rows):
        year=dates[d]
        if k=='D' or year==2015:
            return 1.
        if k=='A':
            return float(j in masks[year])
        if k=='C':
            data=[r for r in rows if dates[r['day']+r['sell']//54]==year-1
                  and membership.get(r['j'])==membership.get(j)]
            return float(not data or sum(r['over_in'] or r['over_out'] for r in data)*3<len(data))
        count=[0,0]
        good=[0,0]
        for r in rows:
            if dates[r['day']+r['sell']//54]<year:
                i,v=r['day'],r['j']
                a=int(now[i,v]<=.97*before[i,v])
                count[a]+=1
                good[a]+=int(r['x']>=before[i,v])
        diff=good[1]*count[0]-good[0]*count[1]
        return float(diff==0 or (diff>0)==(now[d,j]<=.97*before[d,j]))
    p.check_weight=weight
    return fixed193(p,sig)


def verify215(p,sig):
    from fractions import Fraction
    from statistics import median
    r=fixed193(p,sig)
    initial={}
    for j in range(sig['Dsignal'].shape[1]):
        pending=list(np.nonzero(sig['Dsignal'][:,j])[0]+p.first)
        while pending:
            start=pending[0]
            while pending and pending[0]<start+20:
                initial[pending.pop(0),j]=start
    def weight(k,d,j,rows):
        if k=='B':
            recent=[r for r in rows[::-1] if r['j']==j][:2]
            if sum(v['over_in'] or v['over_out'] for v in recent)==2:
                return .5
        return 1.
    def ceiling(k,i,j,cfg,cap):
        px=p.high if cfg.upper else p.low
        def estimate(t,slot):
            x=[px[v,j,slot]*p.volume[v,j,slot] for v in range(t-1,t-41,-1)
               if np.isfinite(px[v,j,slot]+p.close[v,j,-1])]
            return Fraction(str(median(x[:20]))) if len(x)>=20 else 0
        if k=='A':
            return min(cap,estimate(i,2+cfg.delay),estimate(i,8))
        if k=='C':
            return min(cap,estimate(initial[i,j],46+cfg.delay))
        return cap
    p.check_weight=weight
    p.verify_ceiling=ceiling
    return r


def verify216(p,sig):
    from .verify_path import sectors
    from series03.verify_orders import recovery
    from series03.verify import check
    z,s,w,_=source184(p)
    x,y,h,_=recovery(p)
    for k in 'ABCDT':
        until=np.full(w.shape[1],-1)
        wend=until.copy()
        due=np.zeros_like(z)
        a,c=z.copy(),s.copy()
        for i in np.flatnonzero((w|h).any(1)):
            def take_short(j):
                due[i,j]=62
                a[i,j],c[i,j]=x[i,j],y[i,j]
                until[j]=i+1
            if k in 'AT':
                for j in np.flatnonzero(h[i]&(until<i)):
                    take_short(j)
            if k!='T':
                for j in np.flatnonzero(w[i]):
                    if wend[j]>=i or (until[j]>=i and k!='A'):
                        continue
                    d=max(i,until[j]+1)
                    due[d,j]=54*(i+5-d)+8
                    a[d,j],c[d,j]=z[i,j],s[i,j]
                    wend[j]=until[j]=i+5
            if k in 'BC':
                for j in np.flatnonzero(h[i]&(until<i)):
                    if k=='C' and any(j in g and any(wend[v]>=i for v in g) for g in sectors()):
                        continue
                    take_short(j)
        check(p,sig,k,a,c,due>0)
        assert np.array_equal(sig[k+'anchor'],due[p.first:]) and (sig[k+'weight']==1).all()
    return {k:46 for k in 'ABCDT'}


def verify217(p,sig):
    from series03.verify_orders import recovery,up
    from series03.verify import impulses,check
    from series02.verify import old_median
    z,s,u=up(p)
    n=reserve(p,u,5)
    y=p.close[:,:,45]
    v=np.log(y/p.market[:,45,3,None])
    a=np.full_like(v,278.)
    d=np.full_like(v,62.)
    for i,j in zip(*np.where(n)):
        if not p.close[i+1,j,1]<p.close[i+1,j,0]:
            a[i,j]=d[i,j]=56
        else:
            m=v[i-20:i,j].mean()
            a[i,j]=next((54*t+46 for t in range(1,5) if v[i,j]<m<=v[i+t,j]),278)
    check(p,sig,'D',z,s,n)
    assert np.array_equal(sig['Danchor'],d[p.first:])
    x,r,h,_=recovery(p)
    q,b,w,_=source184(p)
    for k in 'ABC':
        f=np.zeros_like(n)
        price,spread,due=z.copy(),s.copy(),a.copy()
        for j in range(f.shape[1]):
            start=p.first
            for i in np.flatnonzero(n[:,j]|w[:,j]|h[:,j]):
                if i<start:
                    continue
                if n[i,j]:
                    start=i+6
                elif k!='A' and w[i,j]:
                    price[i,j],spread[i,j],due[i,j]=q[i,j],b[i,j],278
                    start=i+6
                elif k=='C' and h[i,j]:
                    price[i,j],spread[i,j],due[i,j]=x[i,j],r[i,j],62
                    start=i+2
                else:
                    continue
                f[i,j]=True
        check(p,sig,k,price,spread,f)
        assert np.array_equal(sig[k+'anchor'],due[p.first:])
    z,s,u=next(impulses(p))
    t=np.zeros_like(u)
    for j in range(t.shape[1]):
        t[p.first+(-j)%6:-5:6,j]=True
    check(p,sig,'T',z,s,t&np.isfinite(z+old_median(z))&(s>0))
    assert np.all(sig['Tanchor']==278) and all(np.all(sig[k+'weight']==1) for k in 'ABCDT')
    return {k:46 for k in 'ABCDT'}

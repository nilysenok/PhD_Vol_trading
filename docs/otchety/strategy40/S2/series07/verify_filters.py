"""A second reconstruction of skipped, simultaneous and differently timed trades."""
from statistics import median
import numpy as np
from audit import integer,amount
from .verify_late import bind,check_origins,pressure


def verify(p,sig,signal,allowed,slot=51,overnight=False):
    p.permitted=allowed
    p.overnight='ABCU' if overnight else ''
    entry=bind(p,sig,{slot:dict.fromkeys('ABCU',signal)})
    def term_check(x,y,v,cfg):
        total=[[0]*3 for _ in range(2)]
        for a,b in zip(x,y):
            assert (a['day'],a['j'])==(b['day'],b['j'])
            q=min(int(a['q']),int(b['q']))
            t=total[int(a['day']>=p.split)]
            diff=int(a['net']-b['net'])
            for h,name in enumerate(('o','x')):
                direction=1-2*h
                def value(r):
                    px=amount(r[name],q,cfg.bp*direction)
                    return direction*integer(px)+integer(px/2000)
                piece=value(b)-value(a)
                t[h]+=piece
                diff-=piece
            t[2]+=diff
        assert np.array_equal(v,np.array(total)/100)
    p.term_check=term_check
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABC':
            check_origins(p,b[k],b['X'],v[k])
            t=np.zeros((2,4),np.int64)
            loss=nonnegative=unavailable=0
            for a,u in zip(b[k],b['U']):
                assert (a['day'],a['j'])==(u['day'],u['j'])
                if a['q']:
                    assert a==u
                elif u['q']:
                    i=int(a['day']>=p.split)
                    loss+=int(u['net']<0)
                    nonnegative+=int(u['net']>=0)
                    t[i]+=[1,max(0,u['net']),max(0,-u['net']),0 if u['over_in'] or u['over_out'] else u['net']]
                else:
                    unavailable+=1
            r=v[k]
            assert (r['skipped_loss'],r['skipped_nonnegative'],r['unavailable'])==(loss,nonnegative,unavailable)
            for label,x,d in zip(('skip','lost','spared','gone'),t.T,(1,100,100,100)):
                assert np.array_equal(r[label],x/d)
    p.prove_pairs=prove
    return entry


def verify319(p,sig):
    raw=pressure(p,49,51)
    allowed={k:np.zeros_like(raw) for k in 'ABC'}
    for d,j in zip(*np.where(raw)):
        if d<p.first:
            continue
        def observation(k,n,age):
            v=[p.low[i,j,k]*p.volume[i,j,k] for i in range(d-age,d)
               if np.isfinite(p.close[i,j,k]+p.close[i,j,53])]
            return median(v[-n:]) if len(v)>=n else np.nan
        x,y=[observation(k,20,40) for k in (51,8)]
        allowed['A'][d,j]=observation(51,5,10)>x
        allowed['B'][d,j]=observation(8,5,10)>y>=x
        allowed['C'][d,j]=x>=1.e8/17 and y>=1.e8/17
    return verify(p,sig,raw,allowed,overnight=True)


def sectors():
    from series04.verify_path import sectors as ids
    return {j:sorted(set(g)-{j}) for g in ids() for j in g}


def universe(p,raw):
    others=sectors()
    valid=np.zeros_like(raw)
    for d,j in zip(*np.where(raw)):
        if j in others and np.isfinite(p.market[d,1:51,3]).all() and np.isfinite(p.market[d,49,0]):
            valid[d,j]=all(np.isfinite(p.open[d,t,49]) and np.isfinite(p.close[d,t,1:51]).all()
                          for t in [j]+others[j])
    return valid


def verify_sector(p,books,v):
    groups=sectors()
    for k in 'UABC':
        count=[0,0]
        cash=np.zeros(2)
        value=np.zeros(2)
        for a in books[k]:
            if not a['q']:
                continue
            d=a['day']+p.first
            names=groups[a['j']]
            assert a['j'] not in names
            r=0.
            for j in names:
                start=p.open[d,j,a['buy']]
                end=p.open[d+a['sell']//54,j,a['sell']%54]
                r+=(end-start)/start/len(names)
            if np.isfinite(r):
                t=int(a['day']>=p.split)
                count[t]+=1
                value[t]+=(a['net']-a['debit']*r)/100
                cash[t]+=a['debit']/100
        assert count==v[k]['sector_n']
        assert np.allclose(v[k]['sector'],value,atol=1.e-6,rtol=0)
        assert np.allclose(v[k]['sector_debit'],cash,atol=1.e-5,rtol=0)
        if k=='U':
            u,y=value,cash
        else:
            diff=np.minimum(y,cash)*(value/cash.clip(min=1)-u/y.clip(min=1))
            assert np.allclose(v[k]['against'],diff,atol=1.e-6,rtol=0)


def verify320(p,sig):
    raw=universe(p,pressure(p,49,51))
    others=sectors()
    allowed={k:np.zeros_like(raw) for k in 'ABC'}
    for d,j in zip(*np.where(raw)):
        m=p.market[d,:,3]
        close=p.close[d,j]
        allowed['A'][d,j]=m[48]<max(m[1:48])<=m[50]
        allowed['B'][d,j]=m[48]<m[45]<=m[50] and max(close[48],close[50])<close[45]
        names=others[j]
        inc=sum(p.close[d,t,50]/p.open[d,t,49] for t in names)
        def ratio(slot):
            other=sum(p.close[d,t,slot]/p.close[d,t,1] for t in names)
            return close[slot]/other
        allowed['C'][d,j]=inc>len(names) and all(ratio(50)<ratio(z) for z in range(1,50))
    entry=verify(p,sig,raw,allowed)
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        verify_sector(p,b,v)
    p.prove_pairs=prove
    return entry


def verify321(p,sig):
    from series04.verify import reserve
    from series04.verify_path import sectors as ids
    from check_signals import robust
    from series02.verify import old_median
    z=np.log(p.close[:,:,50]/p.open[:,:,49])
    z[~np.isfinite(p.close[:,:,49])]=np.nan
    valid=np.isfinite(z).all(1)&(robust(z)>0).all(1)
    events=pressure(p,49,51)&valid[:,None]
    names=[sorted(g) for g in ids()]
    offers=reserve(p,events,4)
    allowed={k:np.zeros_like(offers) for k in 'ABC'}
    for d in np.flatnonzero(offers.any(1)):
        js=np.flatnonzero(offers[d])
        prev=[events[t].sum() for t in range(d-120,d) if valid[t]]
        if len(prev)>=60:
            allowed['A'][d,js[:1] if events[d].sum()>median(prev[-60:]) else js]=True
        for g in names:
            choices=sorted(set(js)&set(g))
            if not choices or sum(z[d,g])>=0:
                continue
            other=[h for h in names if h!=g]
            if not all(np.isfinite(p.close[d,j,46:49]).all() for h in other for j in h):
                continue
            pre=lambda j:np.log(p.close[d,j,48]/p.open[d,j,46])
            if sum(np.mean([pre(j) for j in h]) for h in other)<0<sum(np.mean(z[d,h]) for h in other):
                allowed['B'][d,choices[0]]=True
        if events[d].sum()==1 and sum(z[d]>0)>8:
            allowed['C'][d,js]=True
    entry=verify(p,sig,events,allowed)
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        for k in 'ABCU':
            seen={}
            for r in b[k]:
                if r['q']:
                    seen.setdefault(r['day'],[]).append(int(r['net']))
            sets=[x for x in seen.values() if len(x)>1]
            assert v[k]['several']==len(sets) and v[k]['many']==sum(map(len,sets))
            assert v[k]['together']==sum(map(sum,sets))/100
    p.prove_pairs=prove
    return entry


def verify322(p,sig):
    from functools import lru_cache
    from fractions import Fraction
    from audit import amount,integer
    mask=pressure(p,49,51)
    raw=np.zeros_like(mask)
    allowed={k:raw.copy() for k in 'ABC'}
    refs={}
    exact=lambda x:Fraction(str(x))
    @lru_cache(None)
    def prices(d,j):
        if not np.isfinite(p.close[d,j,1:49]).all():
            return []
        def turnover(h):
            return sum(p.low[d,j,t]*p.volume[d,j,t] for t in range(h-2,h+1))
        hours=sorted(range(3,49,3),key=lambda h:(-turnover(h),h))
        return [exact(p.close[d,j,h]) for h in hours[:4]]
    for i,j in zip(*np.where(mask)):
        if i<p.first or not p.close[i,j,50]<p.close[i-1,j,50]:
            continue
        chosen=prices(i,j)
        if not chosen:
            continue
        past=[prices(d,j)[0] for d in range(i-40,i) if prices(d,j)]
        if len(past)<20:
            continue
        raw[i,j]=True
        newest=exact(p.close[i,j,50])
        for k,y in zip('ABC',(chosen[0],sum(chosen)/4,median(past[-20:]))):
            refs[k,i,j]=y
            allowed[k][i,j]=newest<y and (k!='B' or y<=exact(p.close[i,j,48]))
    entry=verify(p,sig,raw,allowed)
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        for k in 'ABC':
            left=[0,0]
            lost=[0,0]
            for a in b[k]:
                if a['q']:
                    actual=amount(a['o'],a['q'],cfg.bp)
                    ref=refs[k,p.first+a['day'],a['j']]*int(a['q'])
                    diff=integer(ref)-integer(actual)-integer(actual/2000)
                    t=int(a['day']>=p.split)
                    left[t]+=diff
                    lost[t]+=int(diff<=0)
            assert lost==v[k]['vanished'] and [x/100 for x in left]==v[k]['discount']
    p.prove_pairs=prove
    return entry

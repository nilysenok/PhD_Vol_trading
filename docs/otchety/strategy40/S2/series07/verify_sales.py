"""Reconstruct sale dates, quantities and paired attribution independently."""
import numpy as np
from .verify_wait import base,protect


def compare(p,x,y,r):
    totals=np.zeros((4,2),np.int64)
    for a,b in zip(x,y):
        for name in ('day','j','buy','limit','guard','posted','o','q','debit','status'):
            assert a[name]==b[name]
        half=int(a['day']>=p.split)
        change=int(a['sell']!=b['sell'])
        profit=int(a['net']-b['net'])
        assert change or profit==0
        totals[0,half]+=change
        totals[1,half]+=profit
        if not (a['over_in'] or b['over_in'] or a['over_out'] or b['over_out']):
            totals[2,half]+=change
            totals[3,half]+=profit
    for field,t,denom in zip(('changes','profit','clean_n','clean'),totals,(1,100,1,100)):
        assert np.array_equal(r[field],t/denom)


def verify(p,sig,expected,keys='ABCDU',chain=''):
    src=base(p)
    p.signal_slot=src[1]
    entry=protect(p,sig,src,keys,lambda *args:(46,True),{})
    p.expected=expected
    def prove(b,v,cfg):
        for k,r in b.items():
            assert v[k]['later']==sum(r['sell']>r['due'])
            if k!='D':
                compare(p,r,b['U'],v[k])
        for k,ref in zip(chain[1:],chain):
            compare(p,b[k],b[ref],v[k]['step'])
        for k in 'ABC':
            net=np.zeros(2)
            n=[0,0]
            for a,u in zip(b[k],b['U']):
                if not a['q']:
                    continue
                i=p.first+a['day']
                j=int(a['day']>=p.split)
                ref=p.market[i,a['buy'],0]
                x,y=[p.market[i+w['sell']//54,w['sell']%54,0] for w in (a,u)]
                if np.isfinite(ref+x+y):
                    n[j]+=1
                    net[j]+=(a['net']-u['net']-a['debit']*(x-y)/ref)/100
            assert np.allclose(v[k]['equal'],net,rtol=0,atol=1.e-6) and n==v[k]['paired']
    p.prove_pairs=prove
    return entry


def verify311(p,sig):
    def expected(k,i,j,o,q,money,cfg,limit):
        return 54+{'A':2,'B':8,'C':46}[k] if k in 'ABC' else limit
    return verify(p,sig,expected,chain='ABCU')


def check_events(x,u,v):
    counts=[0,0,0]
    loss=missed=0
    for a,b in zip(x,u):
        if a['q'] and a['sell']!=b['sell']:
            counts[a['sell']//54-1]+=int(a['net']-b['net'])
            loss+=int(a['net']<0)
            missed+=int(a['sell']>a['due'])
    assert loss==v['early_loss'] and missed==v['missed']
    assert [a/100 for a in counts]==v['by_night']


def verify312(p,sig):
    from audit import amount,integer
    from fractions import Fraction
    def expected(k,i,j,o,q,money,cfg,limit):
        if k not in 'ABC':
            return 56 if k=='V' else limit
        for due in [56,100,110,154,164,208]:
            day=i+due//54
            slot=due%54-1
            c=p.close[day,j,slot]
            if not np.isfinite(c):
                continue
            if k=='A' and p.open[i,j,p.signal_slot[i,j]-3]<=c:
                return due
            if k=='B':
                y=p.close[i-1,j,45]
                a,b=p.market[i-1,45,3],p.market[day,slot,3]
                f=lambda z:Fraction(str(z))
                if np.isfinite(y+a+b) and f(c)/f(y)>=f(b)/f(a):
                    return due
            if k=='C':
                z=amount(c,q,-cfg.bp)
                if integer(z)-integer(z/2000)>=money:
                    return due
        return limit
    entry=verify(p,sig,expected,'ABCDUV')
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        for k in 'ABC':
            check_events(b[k],b['U'],v[k])
            z=v[k]['short']
            compare(p,b[k],b['V'],z)
            cash=[0.,0.]
            n=[0,0]
            for a,r in zip(b[k],b['V']):
                if not a['q']:
                    continue
                i=p.first+a['day']
                start=p.market[i,a['buy'],0]
                def excess(x):
                    end=p.market[i+x['sell']//54,x['sell']%54,0]
                    return x['net']-x['debit']*(end/start-1)
                d=excess(a)-excess(r)
                if np.isfinite(d):
                    pos=int(a['day']>=p.split)
                    n[pos]+=1
                    cash[pos]+=d/100
            assert np.allclose(z['equal'],cash,atol=1.e-6,rtol=0) and n==z['paired']
    p.prove_pairs=prove
    return entry


def verify313(p,sig):
    from fractions import Fraction
    from statistics import median
    from series02.verify import old_median
    from check_signals import robust
    repeat={}
    for t in range(7,41,3):
        z=np.log(p.close[:,:,t+2]/p.open[:,:,t])
        z[~np.isfinite(p.close[:,:,t:t+3]).all(2)]=np.nan
        repeat[t]=z,old_median(z)-3*robust(z)
    def strong(i,j):
        def cash(t):
            r=p.low[t,j,43:46]*p.volume[t,j,43:46]
            return sum(r) if np.isfinite(p.close[t,j,43:46]).all() else np.nan
        earlier=[v for v in map(cash,range(i-40,i)) if np.isfinite(v)]
        return len(earlier)>=20 and cash(i)>median(earlier[-20:])
    def expected(k,i,j,o,q,money,cfg,limit):
        if k=='C':
            h=p.signal_slot[i,j]
            v,w=repeat[h-3]
            if v[i+1,j]<w[i,j] and v[i+1,j]<0:
                return h+54+cfg.delay
        if k in 'AB':
            for n in (1,2,3):
                t=i+n
                if k=='A':
                    yes=all(p.close[t,j,45]<p.close[y,j,45] for y in range(i,t)) and strong(t,j)
                else:
                    f=lambda z:Fraction(str(z))
                    yes=True
                    for y in (t-1,t):
                        old,new=p.close[y-1:y+1,j,45]
                        a,b=p.market[y-1:y+1,45,3]
                        if not (np.isfinite(old+new+a+b) and f(new)/f(old)<min(1,f(b)/f(a))):
                            yes=False
                if yes:
                    return n*54+46
        return limit
    entry=verify(p,sig,expected)
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABC':
            check_events(b[k],b['U'],v[k])
    p.prove_pairs=prove
    return entry

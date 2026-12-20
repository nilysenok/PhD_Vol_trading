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


def term_setup(p,signal,sig,expected,permitted=None):
    from audit import amount,integer
    from .verify_late import bind,check_origins
    from .verify_sales import compare
    p.permitted=permitted or {}
    p.expected=expected
    entry=bind(p,sig,{51:dict.fromkeys('ABCU',signal)})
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
            x=b[k]
            yes=x['q']>0
            assert np.array_equal(yes,b['U']['q']>0) or k in p.permitted
            compare(p,x[yes],b['U'][yes],v[k])
            score=np.zeros(2)
            num=[0,0]
            missing=skipped=0
            for i,(r,u) in enumerate(zip(x,b['U'])):
                if not r['q']:
                    skipped+=int(u['net'])
                    continue
                assert r['q']==u['q']
                if r['sell']>r['due']:
                    missing+=1
                day=p.first+r['day']
                def market(a):
                    return p.market[day+a['sell']//54,a['sell']%54,0]
                start=p.market[day,r['buy'],0]
                delta=r['net']-u['net']-r['debit']*(market(r)-market(u))/start
                if np.isfinite(delta):
                    part=int(r['day']>=p.split)
                    score[part]+=delta/100
                    num[part]+=1
            assert v[k]['later']==missing and v[k]['omitted']==skipped/100
            assert np.allclose(v[k]['equal'],score,atol=1.e-6,rtol=0) and v[k]['paired']==num
    p.prove_pairs=prove
    return entry


def verify324(p,sig):
    from .verify_sales import compare
    def expected(k,i,j,o,q,money,cfg,limit):
        if k in 'DXU':
            return limit
        if k=='B' and p.close[i+1,j,0]>p.close[i+1,j,1]:
            return 54*2+8
        if k=='C' and p.close[i-1,j,50]>p.close[i,j,50]:
            return limit
        return 54+8
    entry=term_setup(p,pressure(p,49,51),sig,expected)
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        for k in 'ABCU':
            seen={}
            count=trades=0
            for r in reversed(b[k]):
                if r['sell']>r['due'] and r['j'] in seen:
                    nxt=seen[r['j']]
                    assert nxt['day']-r['day']>=5
                    count+=1
                    trades+=int(nxt['q']>0)
                seen[r['j']]=r
            assert v[k]['next_order']==[count,trades]
            if k in 'BC':
                compare(p,b[k],b['A'],v[k]['extension'])
    p.prove_pairs=prove
    return entry


def verify325(p,sig):
    raw=pressure(p,49,51)
    allow=np.zeros_like(raw)
    early={}
    prior={w:[] for w in range(7)}
    funding=[]
    for d,day in enumerate(p.days):
        if d>=2:
            before,last=p.days[d-2:d]
            elapsed=(last-before).days
            prior[before.weekday()].append(elapsed)
            funding.append(round(float(p.rf[d-1])*36500/elapsed,8))
        recent=prior[day.weekday()][-5:]
        early['A',d]=len(recent)==5 and median(recent)>=3
        early['C',d]=len(funding)>=25 and median(funding[-5:])>median(funding[-25:-5])
        allow[p.first+d]=day.day+4<day.days_in_month
    def expected(k,i,j,o,q,money,cfg,limit):
        return 62 if early.get((k,i-p.first),False) else limit
    entry=term_setup(p,raw,sig,expected,dict(B=allow))
    prior_proof=p.prove_pairs
    def prove(b,v,cfg):
        prior_proof(b,v,cfg)
        for k in 'ABCU':
            calendar=0
            net=np.zeros(2)
            cost=np.zeros(2)
            for x in b[k]:
                if x['q']:
                    d=int(x['day'])
                    t=int(d>=p.split)
                    for n in range(d+1,d+1+int(x['sell'])//54):
                        calendar+=(p.days[n]-p.days[n-1]).days
                        cost[t]+=p.rf[n]*x['debit']/100
                    net[t]+=x['net']/100
            assert v[k]['calendar']==calendar
            assert np.allclose(v[k]['rate'],cost,atol=1.e-6,rtol=0)
            assert np.allclose(v[k]['adjusted'],net-cost,atol=1.e-6,rtol=0)
        t=np.zeros((2,4),np.int64)
        for x,u in zip(b['B'],b['U']):
            if x['q']:
                assert x==u
            elif u['q']:
                y=int(u['net'])
                t[int(u['day']>=p.split)]+=[1,max(0,y),max(0,-y),0 if u['over_in'] or u['over_out'] else y]
        for name,val,denom in zip(('skip','lost','spared','gone'),t.T,(1,100,100,100)):
            assert np.array_equal(v['B'][name],val/denom)
    p.prove_pairs=prove
    return entry

"""Reconstruct prior N and R orders from independently rebuilt masks."""
import numpy as np
from series03.verify_orders import up
from series03.verify import check
from series04.verify import reserve
from series05.verify_loss import previous
from series07.verify_late import pressure
from .verify_milestone import verify,bridge
from .verify_prices import exposure,equivalent,earliest_net


def shared(p,x,n):
    starts=set()
    fills=set()
    live={}
    hours=set()
    for a in n:
        d,j=int(a['day']),a['j']
        starts.add((d,j))
        if a['q']:
            buy=54*d+int(a['buy'])
            fills.add((d,j))
            hours.add((buy,j))
            for t in range(buy,54*d+int(a['sell'])):
                assert (t,j) not in live
                live[t,j]=d
    total=np.zeros((2,6,2),np.int64)
    for a in x:
        if not a['q']:
            continue
        d,j=int(a['day']),a['j']
        z=total[int(d>=p.split)]
        end=54*d+int(a['sell'])
        status=[(d,j) in starts,(d,j) in fills,(end,j) in hours]
        dates={live.get((t,j)) for t in range(54*d+int(a['buy']),end)}-{None}
        status.extend([d in dates,any(t<d for t in dates),any(t>d for t in dates)])
        for k,ok in enumerate(status):
            if ok:
                z[k]+=[1,a['net']]
    return total/[1,100]


def verify394(p,sig):
    z,s,u=up(p)
    n=reserve(p,u,5)
    r=reserve(p,previous(p)&pressure(p,49,51),4)
    check(p,sig,'N',z,s,n)
    assert np.all(sig['Nanchor']==278) and np.all(sig['Nweight']==1)
    assert np.all(sig['Canchor']==100)
    temp=dict(sig,Canchor=sig['Tanchor'])
    def event(p,k,i,j,b,o,q,cfg,band):
        if k=='A' and n[i,j]:
            return 45
        if k=='B' and r[i,j]:
            for t in range(b,51):
                if p.close[i,j,t]>=band[1]:
                    return -1
            return 50
        return -1
    def due(p,k,i,j,b,t,cfg):
        if k=='F' or t==50:
            return 51+cfg.delay
        return 46+cfg.delay if t==45 else 0
    entry=bridge(p,verify(p,temp,event,fallback=due))
    entry['N']=np.where(n[p.first:],46,2)
    assert np.array_equal(sig['Nentry'],entry['N'])
    prior,daily=p.prove_pairs,p.attempted
    p.attempted=lambda k,*args:k!='N' and daily(k,*args)
    def state(k,i,j):
        if k=='N' or k=='C' and n[i,j]:
            g,f=p.close[i+1,j,:2]
            if np.isfinite(g) and np.isfinite(f):
                return int(g>f)
        return -1
    def expected(k,i,j,o,q,cost,cfg,limit):
        t=state(k,i,j)
        if k=='N':
            return 56 if t!=1 else limit
        return limit if k=='C' and t==0 else 62
    p.expected=expected
    def prove(b,v,cfg):
        prior({k:b[k] for k in 'ABCTF'},v,cfg)
        for k,book in b.items():
            for a in book:
                d,j=int(a['day']),a['j']
                assert a['morning']==(state(k,d+p.first,j) if a['q'] else -1)
                if k=='N':
                    assert a['trigger']==a['hit']==-1 and a['release']==d+5
                    assert a['known_at']==d*54+46
                    assert all(np.isnan(a[t]) for t in ('floor','center','roof'))
            if k=='N':
                continue
            assert np.array_equal(shared(p,book,b['N']),v[k]['overlap'])
            equivalent(exposure(p,book),exposure(p,b['N']),v[k]['n_market'])
            early=earliest_net(book,p.split)-earliest_net(b['N'],p.split)
            late=book['net'].sum()-b['N']['net'].sum()-early
            assert [early/100,late/100]==v[k]['n_cash']
    p.prove_pairs=prove
    return entry


def verify395(p,sig):
    from .verify_prices import standard
    from .verify_select import validate,with_timing
    clocks={k:np.zeros(p.present.shape[:2],int) for k in 'ABCT'}
    for t in range(10,44,3):
        for i,j in zip(*np.where(standard(p,t))):
            ix=p.market[i,t-9:t-3,3]
            final=p.market[i,t-1,3]
            other=np.arange(17)!=j
            history=p.close[i,other,t-9:t-3]
            ratio=p.close[i,other,t-1]/history.min(1)
            flags=dict(T=True,A=np.isfinite(ix).all() and min(ix)<=final<=max(ix),
                       B=np.isfinite(ix).all() and max(ix)<final,
                       C=np.isfinite(ratio).all() and sum(sorted(ratio)[7:9])>2)
            for k,ok in flags.items():
                if ok and not clocks[k][i,j]:
                    clocks[k][i,j]=t
    return with_timing(p,validate(p,sig,clocks),'T','ABC')

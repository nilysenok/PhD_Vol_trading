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


def verify396(p,sig):
    from .verify_prices import standard
    from .verify_select import validate,with_timing
    from k12dev import NAMES
    from rules81 import SECTORS
    groups=[[NAMES.index(q) for q in x.split()] for x in SECTORS]
    peer={j:a for g in groups for j,a in zip(g,g[1:]+g[:1])}
    clocks={k:np.zeros(p.present.shape[:2],int) for k in 'ABCTU'}
    for h in range(43,9,-3):
        for i,j in zip(*np.where(standard(p,h))):
            if j not in peer:
                continue
            g,=[g for g in groups if j in g]
            a=peer[j]
            clocks['T'][i,j]=clocks['U'][i,a]=h
            x=p.close[i]
            o=p.open[i,:,h-3]
            ratio=x[j,h-9:h-3]/x[a,h-9:h-3]
            if np.isfinite(x[a,h-9:h]).all() and min(ratio)<=o[j]/o[a]<=max(ratio) and x[j,h-1]/x[a,h-1]<min(ratio):
                clocks['A'][i,j]=h
            rest=[l for l in g if l!=j]
            if not np.isfinite(x[rest,h-3:h]).all():
                continue
            r=[x[l,h-1]/o[l] for l in rest]
            if all(x[j,h-1]/o[j]<v<1 for v in r):
                clocks['B'][i,j]=h
            m=p.market[i,h-1,3]/p.market[i,h-3,0]
            if sum(r)/len(r)<m and all(x[l,h-2]<=x[l,h-1] for l in rest):
                clocks['C'][i,j]=h
    entry=with_timing(p,validate(p,sig,clocks),'T','ABC')
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k,r in b.items():
            n=np.zeros(2,int)
            result=np.zeros(2)
            for x in r:
                j=x['j']
                if k=='U':
                    assert peer[x['peer']]==j
                else:
                    assert x['peer']==(-1 if k=='W' else peer[j])
                if not x['q'] or k not in 'ABC':
                    continue
                i=p.first+x['day']
                h,t=divmod(int(x['sell']),54)
                start=p.open[i,peer[j],x['buy']]
                end=p.open[i+h,peer[j],t]
                if not np.isfinite(start+end):
                    continue
                z=int(x['day']>=p.split)
                n[z]+=1
                result[z]+=x['net']-x['debit']*(end-start)/start
            if k in 'ABC':
                assert np.array_equal(n,v[k]['tracked'])
                assert np.allclose(result/100,v[k]['sector'],atol=1.e-6,rtol=0)
    p.prove_pairs=prove
    return entry


def verify397(p,sig):
    from .verify_prices import standard,assignment,basis
    from .verify_select import validate
    first=assignment(p,standard)
    a,b,c=[np.zeros_like(first) for _ in range(3)]
    mids={h:basis(p,h)[1] for h in range(10,44,3)}
    for i,day in enumerate(first):
        prior=sorted((int(h),j) for j,h in enumerate(day) if h)
        if not prior:
            continue
        for t,j in prior:
            if sum(h<t for h,_ in prior)>=2:
                b[i,j]=t
        h,j=prior[0]
        if len(prior)>1 and prior[1][0]==h:
            continue
        a[i,j]=h
        for t,k in prior[1:]:
            if (p.close[i,j,h:t]>=mids[h][i,j]).any():
                c[i,day==t]=t
                break
    entry=validate(p,sig,dict(A=a,B=b,C=c,T=first))
    old=p.prove_pairs
    def prove(books,v,cfg):
        old(books,v,cfg)
        for k in 'ABCT':
            byday={}
            for r in books[k]:
                assert r['initial']==r['buy']-cfg.delay
                if r['q']:
                    byday.setdefault(r['day'],[]).append(int(r['net']))
            z=np.zeros((2,3),np.int64)
            for d,values in byday.items():
                if len(values)>1:
                    z[int(d>=p.split)]+=[1,len(values),sum(values)]
            assert np.array_equal(v[k]['wave'],z/[1,1,100])
    p.prove_pairs=prove
    return entry


def verify398(p,sig):
    from .verify_prices import standard,usual
    from .verify_select import validate,with_timing
    reg=usual(p)
    clocks={k:np.zeros_like(reg) for k in 'ABCTU'}
    for h in range(43,9,-3):
        fired=standard(p,h)
        for i,j in zip(*np.where((reg==h)|fired)):
            q=p.volume[i,j,h-9:h].tolist()
            if not all(v>0 for v in q) or not np.isfinite(p.close[i,j,h-9:h]).all():
                continue
            o=p.open[i,j,h-3]
            x,y,z=p.close[i,j,h-3:h]
            flags=[sum(q[6:])<min(sum(q[:3]),sum(q[3:6])),
                   x<o and max(q[:6])<q[6]>q[7]>q[8],
                   q[6]<q[7]<q[8] and abs(z-y)<min(abs(y-x),abs(x-o))]
            if fired[i,j]:
                clocks['T'][i,j]=h
                for k,ok in zip('ABC',flags):
                    if ok:
                        clocks[k][i,j]=h
            if reg[i,j]==h and any(flags):
                clocks['U'][i,j]=h
    return with_timing(p,validate(p,sig,clocks),'T','ABC')


def verify399(p,sig):
    from .verify_prices import standard
    from .verify_select import validate,with_timing
    clocks={k:np.zeros(p.present.shape[:2],int) for k in 'ABCT'}
    for t in range(43,9,-3):
        for i,j in zip(*np.where(standard(p,t))):
            from fractions import Fraction
            x=[Fraction(str(y)) for y in p.close[i,j,t-9:t-3]]
            r=set(abs(x[u]-x[u-1]) for u in range(1,6))-{0}
            flags=[len(r)>1 and min(x)-Fraction(str(p.close[i,j,t-1]))>=min(r)+min(r-{min(r)}),
                   all(q[i,j,t-2]>q[i,j,t-1] for q in (p.low,p.high,p.close)),len(set(x))==6]
            clocks['T'][i,j]=t
            for k,ok in zip('ABC',flags):
                if ok:
                    clocks[k][i,j]=t
    return with_timing(p,validate(p,sig,clocks),'T','ABC')


def verify400(p,sig):
    from .verify_prices import standard
    from .verify_select import validate,with_timing
    clocks={k:np.zeros(p.present.shape[:2],int) for k in 'ABCT'}
    for t in range(43,9,-3):
        for i,j in zip(*np.where(standard(p,t))):
            y=p.close[i,j]
            m=sorted(y[1:7])
            r=(m[2]+m[3])/2
            x=y[t-9:t-3]
            flags=[False]*3
            if t>15 and np.isfinite(m).all():
                flags=[min(x)>m[5],max(x)<m[0],x[-1]>x[0] and min(x)>=r and p.open[i,j,t-3]>r>y[t-1]]
            clocks['T'][i,j]=t
            for k,ok in zip('ABC',flags):
                if ok:
                    clocks[k][i,j]=t
    return with_timing(p,validate(p,sig,clocks),'T','ABC')

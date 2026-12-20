"""Reconstruct calendar priorities, nonoverlapping mandates and signed differences."""
from statistics import median
import numpy as np
from series05.verify_loss import hits
from series04.verify import reserve
from .verify_day import clock_rows,install_proof


def sources(p):
    z,s,u=hits(p)
    signal=u
    prev=tuple(np.roll(v,1,0) for v in (p.close[:,:,45],z,s))
    a=np.zeros_like(u,int)
    vals=[np.full_like(z,np.nan) for _ in range(3)]
    p.late_hit=np.zeros_like(u)
    for h,y,sc,cases in clock_rows(p):
        new=(a==0)&cases[0]
        a[new]=h+3
        for r,v in zip(vals,[p.open[:,:,h],y,sc['A']]):
            r[new]=v[new]
        if h>=28:
            p.late_hit|=cases[0]
    day=reserve(p,a>0,4)
    return {1:(signal,np.full(a.shape,2),prev),2:(day,a,vals)}


def merged(p,early,late):
    selected=np.zeros_like(early,int)
    for j in range(17):
        free=p.first
        for i in np.flatnonzero(early[:,j]|late[:,j]):
            if i>=free and i+4<len(early):
                selected[i,j]=1 if early[i,j] else 2
                free=i+5
    return selected


def check(p,sig,src,choices,due=None,releases=None):
    entry={}
    for k,index in choices.items():
        first=p.first
        expected=np.full(index.shape,2)
        for t,(_,slots,vals) in src.items():
            selected=index==t
            expected[selected]=slots[selected]
        entry[k]=expected[first:]
        active=index>0
        assert np.array_equal(index[first:],sig[k+'origin'])
        anchor=due[k] if due is not None else np.full(active.shape,224)
        assert np.array_equal(sig[k+'anchor'],anchor[first:])
        end=anchor//54+np.arange(len(index))[:,None]-first if releases is None else releases[k]
        assert np.array_equal(sig[k+'release'],np.where(active,end,-1)[first:])
        for j in range(17):
            dates=np.flatnonzero(active[:,j])
            assert (end[dates[:-1],j]+first<dates[1:]).all()
        for field in ('signal','accept'):
            assert np.array_equal(sig[k+field],active[first:])
        for n,field in enumerate(('reference','shock','scale')):
            value=np.full(index.shape,np.nan)
            for i,j in zip(*np.where(active)):
                value[i,j]=src[index[i,j]][2][n][i,j]
            assert np.allclose(sig[k+field],value[first:],atol=1.e-12,rtol=0,equal_nan=True)
        assert (sig[k+'weight']==1).all() and np.isposinf(sig[k+'target']).all()
    install_proof(p)
    prior=p.proof
    def proof(key,book,report):
        prior(key,book,report)
        for r in book:
            idx=r['day'],r['j']
            assert r['origin']==sig[key+'origin'][idx] and r['release']==sig[key+'release'][idx]
            assert r['sell']<0 or r['day']+r['sell']//54<=r['release']
        for flag in range(1,5):
            vals=[int(r['net']) for r in book if r['q']>0 and r['origin']==flag]
            assert len(vals)==report['counts'][flag-1] and sum(vals)/100==report['pieces'][flag-1]
    p.proof=proof
    return entry


def verify292(p,sig):
    src=sources(p)
    d,t=src[1][0],src[2][0]
    good=d.copy()
    valid=d.copy()
    for i,j in zip(*np.where(d)):
        v=[p.low[h,j,2]*p.volume[h,j,2] for h in range(i-40,i) if p.present[h,j,2] and p.present[h,j,53]]
        good[i,j]=len(v)>=20 and median(v[-20:])*17>=100_000_000
        valid[i,j]=not p.late_hit[i-1,j]
    choices=dict(A=merged(p,d,t),B=merged(p,good,t),C=merged(p,valid,t),D=d,T=2*t)
    return check(p,sig,src,choices)


def evening(p,src):
    from series03.verify_orders import up
    z,s,u=up(p)
    active=reserve(p,u,5)
    src[3]=active,np.full(z.shape,46),(p.close[:,:,45],z,s)
    return active


def verify293(p,sig):
    from series03.verify_orders import recovery
    src=sources(p)
    u=evening(p,src)
    t,d=src[1][0],src[2][0]
    h=recovery(p)[2]
    choices=dict(D=d*2,T=t,U=u*3)
    for k in 'ABC':
        choices[k]=np.zeros_like(d,int)
    due={k:np.full(d.shape,278 if k=='U' else 224) for k in choices}
    for i,j in zip(*np.where(d)):
        choices['A'][i,j]=0 if u[i-5:i,j].any() else 2
        choices['C'][i,j]=2 if h[i-20:i,j].any() else 0
        starts=np.flatnonzero(t[i-3:i+1,j])
        if len(starts):
            start=i-3+starts[0]
            if not d[start:i,j].any():
                choices['B'][i,j]=2
                due['B'][i,j]=224-54*(i-start)
    def expected(k,i,j,o,q,paid,cfg,limit):
        return 56 if k=='U' and not t[i+1,j] else limit
    p.expected=expected
    return check(p,sig,src,choices,due)


def verify294(p,sig):
    from .verify_day import observations
    src=sources(p)
    g=p.close[:,:,0]
    f=p.close[:,:,1]
    u=f<g
    at=np.zeros_like(f,int)
    vals=[np.full_like(f,np.nan) for _ in range(3)]
    for h,z,sc,valid in observations(p):
        new=(at==0)&valid
        at[new]=h+3
        for target,y in zip(vals,[p.open[:,:,h],z,sc]):
            target[new]=y[new]
    src[3]=(at>0,at,vals)
    src[4]=(u,np.full_like(at,2),[g,np.log(f/g),np.ones_like(g)])
    code,due,parent={},{},{}
    for k in 'ABCDTUVW':
        m=2 if k in ('B','T','W') else 1
        e=src[m][0]
        code[k]=e*m
        due[k]=np.where(e&(k not in 'VW'),62,224)
        parent[k]=np.full_like(at,-1)
        for i,j in zip(*np.where(e)):
            parent[k][i,j]=i-p.first
            if k not in 'ABCU':
                continue
            trigger=at if k=='A' else u
            times=np.flatnonzero(trigger[i+2:i+4,j])
            if not len(times):
                continue
            when=i+2+times[0]
            if k=='C' and not at[when,j]:
                continue
            code[k][when,j]=4 if k in 'BU' else 3
            due[k][when,j]=116 if times[0]==0 else 62
            parent[k][when,j]=i-p.first
        assert np.array_equal(parent[k][p.first:],sig[k+'episode'])
    entry=check(p,sig,src,code,due)
    def weight(k,d,j,prior):
        target=parent[k][d+p.first,j]
        if target==d:
            return 1
        assert d-target in (2,3)
        return int(any(r['j']==j and r['day']==target and r['q']>0 and
                       r['sell']>=54 and r['sell']//54+target<d for r in prior))
    p.check_weight=weight
    prior=p.proof
    def proof(key,book,report):
        prior(key,book,report)
        assert np.array_equal(book['episode'],parent[key][book['day']+p.first,book['j']])
        assert (book['day']+book['sell']//54<=book['episode']+4).all()
    p.proof=proof
    return entry


def verify295(p,sig):
    from series03.verify_orders import recovery
    from .verify_day import observations
    src=sources(p)
    z,s,u,_=recovery(p)
    d=reserve(p,u,1)
    src[3]=d,np.full(d.shape,46),(p.close[:,:,45],z,s)
    t=src[2][0]
    a=d&np.logical_or.reduce([h[3] for h in observations(p)])
    b=t.copy()
    b[1:]=t[1:]&~d[:-1]
    c=np.zeros_like(d,int)
    for j in range(17):
        resume=p.first
        for i in np.flatnonzero(d[:,j]|t[:,j]):
            if i>=resume:
                c[i,j]=2 if t[i,j] else 3
                resume=i+(5 if t[i,j] else 2)
    codes=dict(A=3*a,B=2*b,C=c,D=3*d,T=2*t)
    due={k:224-162*(x==3) for k,x in codes.items()}
    return check(p,sig,src,codes,due)


def verify296(p,sig):
    from series03.verify_orders import recovery
    from .verify_later import neighbors
    src=sources(p)
    z,s,u,_=recovery(p)
    d=reserve(p,u,1)
    src[3]=d,np.full(d.shape,46),(p.close[:,:,45],z,s)
    t=src[2][0]
    c=np.zeros_like(d,int)
    for j in range(17):
        resume=p.first
        for i in np.flatnonzero(d[:,j]|t[:,j]):
            if i>=resume:
                c[i,j]=2 if t[i,j] else 3
                resume=i+(5 if t[i,j] else 2)
    entry=check(p,sig,src,dict.fromkeys('ABCD',c),dict.fromkeys('ABCD',224-162*(c==3)))
    groups=neighbors()
    def members(j):
        if j in groups:
            return groups[j]
        return [v for v in range(17) if v!=j and v not in groups]
    from functools import lru_cache
    @lru_cache(None)
    def weak(i,j,h):
        def cash(t):
            return sum(p.low[t,j,v]*p.volume[t,j,v] for v in range(h-3,h))
        history=[cash(l) for l in range(i-120,i) if p.present[l,j,h-3:h].all()]
        return len(history)>=60 and cash(i)<median(history[-60:])
    def weight(k,d,j,prior):
        i=d+p.first
        h=entry[k][d,j]
        if k=='A' and weak(i,j,h) and any(weak(i,l,h) for l in members(j)):
            return .5
        if k=='B' and any(c[i,l] and entry[k][d,l]==h for l in members(j)):
            return 0
        if k=='C' and h>=31:
            last=[r for r in prior if r['j']==j and entry['D'][r['day'],j]>=31]
            if len(last)>=5 and sum(bool(r['over_in'] or r['over_out']) for r in last[-5:])>1:
                return .5
        return 1
    p.training,p.check_weight=True,weight
    return entry


def verify297(p,sig):
    from .verify_pause import original_group
    from .verify_day import observations
    src=sources(p)
    m=src[1][0]
    s=original_group(p,m)
    blank=np.full(m.shape,np.nan)
    first,second=np.zeros_like(m,int),np.zeros_like(m,int)
    for case,rows,index in ((2,clock_rows(p),first),(3,observations(p),second)):
        vals=[blank.copy() for _ in range(3)]
        for h,z,sc,valid in rows:
            if case==2:
                if not 28<=h<=37:
                    continue
                valid=valid[0]
                sc=sc['A']
            new=(index==0)&valid
            index[new]=h+(6 if case==2 else 3)
            for target,y in zip(vals,[p.open[:,:,h],z,sc]):
                target[new]=y[new]
        src[case]=(index>0,index,vals)
    y=p.close[:,:,1:28]
    eligible=(first>0)&np.isfinite(y).all(2)&(y[:,:,0]<p.close[:,:,0])
    afternoon=reserve(p,eligible,4)&(y.max(2)<p.close[:,:,0])
    joint=merged(p,m,afternoon)
    code,due,parent={},{},{}
    slots=np.full(m.shape,2)
    for k in 'ABCDTUVW':
        code[k]=np.zeros_like(first)
        due[k]=np.full_like(first,224)
        parent[k]=np.full_like(first,-1)
        if k in 'VW':
            step=140 if k=='V' else 90
            for j in range(17):
                for val in range(0,len(m)+112,step):
                    d=val-7*j
                    if 0<=d<len(m)-p.first-4:
                        i=p.first+d
                        code[k][i,j]=4
                        parent[k][i,j]=d
                        if k=='W' and val%(2*step):
                            slots[i,j]=43
                        if not val%(3*step):
                            due[k][i,j]=62
        else:
            x=m.astype(int) if k in 'AD' else joint
            for i,j in zip(*np.where(x)):
                code[k][i,j]=x[i,j]
                parent[k][i,j]=i-p.first
                early=x[i,j]==1 and not s[i,j]
                if early or k in 'DTU':
                    due[k][i,j]=62
                if k in 'CU' and early:
                    times=np.flatnonzero(second[i+2:i+4,j])
                    if len(times):
                        t=i+2+times[0]
                        code[k][t,j]=3
                        parent[k][t,j]=i-p.first
                        due[k][t,j]=116 if k=='C' and t==i+2 else 62
        assert np.array_equal(parent[k][p.first:],sig[k+'episode'])
    src[4]=(code['V']+code['W']>0,slots,[blank]*3)
    entry=check(p,sig,src,code,due)
    def weight(k,d,j,prior):
        target=parent[k][d+p.first,j]
        if target==d:
            return 1
        assert k in 'CU' and d-target in (2,3)
        return int(any(r['j']==j and r['day']==target and r['q']>0 and
                       r['sell']>=54 and r['sell']//54+target<d for r in prior))
    p.check_weight=weight
    prior=p.proof
    def proof(key,book,report):
        prior(key,book,report)
        assert np.array_equal(book['episode'],parent[key][book['day']+p.first,book['j']])
        assert (book['day']+book['sell']//54<=book['episode']+4).all()
    p.proof=proof
    return entry

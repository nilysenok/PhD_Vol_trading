"""Rebuild N with independent prices, and check full-period and split accounting."""
import numpy as np
from series07.verify_final import verify332
from series07.verify_sales import compare
from series03.verify_orders import up
from series04.verify import reserve


def earliest_net(book,split):
    result=0
    for a in book[book['day']<split]:
        result+=int(a['net'])-sum(a['future_net'][split-int(a['day'])-1:])
    return result


def verify(p,sig,decision,conditional=False):
    if conditional:
        from .verify_conditional import schedule
        entry=schedule(p,sig)
    else:
        entry=verify332(p,sig)
    old=p.prove_pairs
    dates=reserve(p,up(p)[2],5)
    def expected(k,i,j,o,q,cost,cfg,limit):
        if k=='U' and not conditional:
            return 440
        if k in 'TX':
            return 224
        found=np.flatnonzero(dates[i:i+4,j])
        offset=int(found[0]) if len(found) else None
        return decision(p,k,i,j,offset,o,q,cost,cfg)
    p.expected=expected
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABC':
            x,y=b[k],b['X']
            first=earliest_net(x,p.split)-earliest_net(y,p.split)
            assert v[k]['frequent']==[first/100,(sum(x['net'])-sum(y['net'])-first)/100]
            if k!='A':
                compare(p,b[k],b['A'],v[k]['versus_a'])
    p.prove_pairs=prove
    return entry


def verify338(p,sig):
    def decision(p,k,i,j,lag,o,q,cost,cfg):
        nights=8
        if lag is not None:
            nights=4
            morning=i+lag+1
            g,f=p.close[morning,j,:2]
            if k=='B' and g>f:
                nights=lag+5
            if k=='C' and (not np.isfinite(f) or f<p.close[morning-1,j,45]):
                nights=lag+1
        return 54*nights+8
    return verify(p,sig,decision)


def verify339(p,sig):
    def decision(p,k,i,j,lag,o,q,cost,cfg):
        nights=4 if lag is not None or k=='A' else 5
        slot=8 if lag is not None else 2 if k=='B' else 46
        return nights*54+slot
    entry=verify(p,sig,decision)
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k,r in [('A','T'),('B','A'),('C','B')]:
            compare(p,b[k],b[r],v[k]['step'])
        for name,val in [('without',False),('observed',True)]:
            x,y=b['U'],b['C']
            m=(x['nday']!=-1)==val
            compare(p,x[m],y[m],v['U'][name])
    p.prove_pairs=prove
    return entry


def verify340(p,sig):
    from audit import amount,integer
    dates=reserve(p,up(p)[2],5)
    def alarm(i,j):
        return next((h for h in range(4,8) if dates[i+h,j]),None)
    def decision(p,k,i,j,lag,o,q,cost,cfg):
        if lag is not None:
            return 224
        h=alarm(i,j)
        if h is None or k=='U':
            return 440
        t=i+h
        f=p.close[t+1,j,1]
        chosen='B' if f<p.close[t,j,45] else 'C' if np.isfinite(f) else ''
        return (h+1)*54+8 if k=='A' or k==chosen else 440
    entry=verify(p,sig,decision,True)
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        for k in 'ABCU':
            values=np.zeros((3,4),np.int64)
            for x in b[k]:
                if not x['q'] or x['nday']>=0:
                    continue
                i,j=p.first+int(x['day']),x['j']
                h=alarm(i,j)
                if h is not None:
                    e=p.close[i+h,j,45]
                    rest=integer(amount(e,int(x['q']),0))-x['debit']
                    values[:,h-4]+=[1,rest,int(x['net'])-rest]
            for label,w,scale in zip(('second','before_second','after_second'),values,(1,100,100)):
                assert np.array_equal(v[k][label],w/scale)
    p.prove_pairs=prove
    return entry


def verify341(p,sig):
    def decision(p,k,i,j,lag,o,q,cost,cfg):
        if lag is not None:
            return 224
        if k=='U':
            return 440
        first=sig[k+'reference'][i-p.first,j]
        g,f=p.close[i+4,j,:2]
        if not np.isfinite(f):
            return 224
        accepted='B' if first<=f else 'AC' if g<f else 'A'
        return 440 if k in accepted else 224
    entry=verify(p,sig,decision,True)
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        n=0
        for a,z,t,u in zip(*(b[k] for k in 'ABTU')):
            if not t['q'] or t['nday']>=0:
                continue
            if np.isfinite(p.close[p.first+t['day']+4,t['j'],1]):
                assert a['net']+z['net']==t['net']+u['net']
            else:
                n+=1
                assert a['sell']==z['sell']==t['sell']
        assert n==v['T']['no_f']
    p.prove_pairs=prove
    return entry


def verify342(p,sig):
    from fractions import Fraction
    def decision(p,k,i,j,lag,o,q,cost,cfg):
        if lag is not None:
            return 224
        if k=='U':
            return 440
        prev=Fraction(str(o))
        night=day=Fraction(1)
        gaps=[]
        for t in range(i,i+4):
            value=p.open[t+1,j,1]
            if not np.isfinite(value):
                return 224
            stamp=max(np.flatnonzero(np.isfinite(p.close[t,j])))
            close=Fraction(str(p.close[t,j,stamp]))
            day*=close/prev
            prev=Fraction(str(value))
            gaps.append(prev/close)
            night*=gaps[-1]
        if k=='A':
            return 440 if night<1 else 224
        if k=='B':
            return 440 if night>1 and day<1 else 224
        return 440 if gaps[1]<gaps[2]<gaps[3] else 224
    return verify(p,sig,decision,True)


def verify343(p,sig):
    import pandas as pd
    from series07.verify_final import protected_fill,flow_check
    from series05.verify_loss import previous
    fast=previous(p)
    evening=p.close[:,:,45]
    valid=pd.DataFrame(evening).shift().rolling(50).std().values>0
    def decision(p,k,i,j,lag,o,q,cost,cfg):
        if k=='W':
            return 440
        if lag is not None or not valid[i+4,j]:
            return 224
        if k=='A':
            return 440 if fast[i+4,j] else 224
        if fast[i+4,j]:
            return 224
        if k=='C':
            returns=[b/a-1 for x,(a,b) in enumerate(zip(evening[i],evening[i+3]))
                     if x!=j and np.isfinite(a+b)]
            return 440 if len(returns)>=12 and np.median(returns)>0 else 224
        h=5
        while h<8 and not fast[i+h,j]:
            h+=1
        return h*54+8
    entry=verify(p,sig,decision)
    mask=np.zeros_like(fast[p.first:])
    for d in range(len(mask)-8):
        for j in np.flatnonzero(fast[d+p.first]):
            mask[d,j]=(d+7*j)%12==0
    entry['W']=np.where(mask,25,2)
    assert np.array_equal(mask,sig['Wsignal']) and np.array_equal(sig['Wentry'],entry['W'])
    assert np.array_equal(mask&np.isfinite(p.close[p.first:,:,24]),sig['Waccept'])
    assert all(np.isnan(sig['W'+name]).all() for name in ('reference','scale','shock'))
    assert np.isposinf(sig['Wtarget']).all() and (sig['Wweight']==1).all() and (sig['Wanchor']==440).all()
    prior=p.submitted
    p.submitted=lambda row,k,*args:protected_fill(row,k,*args,p) if k=='W' else prior(row,k,*args)
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABC':
            flow_check(p,b[k],b['W'],v[k]['ordinary'],cfg)
    p.prove_pairs=prove
    return entry


def verify344(p,sig):
    from series04.verify_path import sectors
    from functools import lru_cache
    groups={j:[m for m in g if j!=m] for g in sectors() for j in g}
    cash=p.low[:,:,1:53]*p.volume[:,:,1:53]
    daily=np.nansum(cash,axis=2)
    daily[np.isfinite(cash).sum(axis=2)<40]=np.nan
    @lru_cache(None)
    def ratio(i,j):
        past=daily[i-40:i,j]
        tail=past[np.isfinite(past)][-20:]
        if len(tail)!=20:
            return np.nan
        return sum(daily[i+1:i+4,j])/3/np.median(tail)
    def decision(p,k,i,j,lag,o,q,cost,cfg):
        if lag is not None:
            return 224
        if k=='U':
            return 440
        r=ratio(i,j)
        if k=='B':
            others=[ratio(i,m) for m in groups.get(j,[])]
            return 440 if r>1 and others and np.median(others)<=1 else 224
        if k=='C':
            return 440 if r>=1 and (np.diff(daily[i+1:i+4,j])>0).all() else 224
        return 440 if r<1 else 224
    return verify(p,sig,decision,True)


def verify345(p,sig):
    from decimal import Decimal,localcontext
    from series04.verify_path import sectors
    members={j:[x for x in g if x!=j] for g in sectors() for j in g}
    def decision(p,k,i,j,lag,o,q,cost,cfg):
        if lag is not None:
            return 224
        if k=='U':
            return 440
        if j not in members:
            return 224
        slot=sig[k+'entry'][i-p.first,j]+cfg.delay
        group=members[j]
        for h in range(4,8):
            idx=[*group,j]
            a=p.open[i,idx,slot]
            b=p.close[i+h,idx,1]
            if not np.isfinite(a+b).all():
                if h==4:
                    return 224
                continue
            with localcontext() as ctx:
                ctx.prec=96
                base=[Decimal(str(v)) for v in a]
                values=[Decimal(str(v)) for v in b]
                if len(group)==1:
                    right=values[0]
                    den=base[0]
                else:
                    right=values[0]*base[1]+values[1]*base[0]
                    den=2*base[0]*base[1]
                behind=values[-1]*den<right*base[-1]
                if k=='B':
                    return 440 if values[-1]<base[-1] and right>=den else 224
                if not behind:
                    return h*54+8
                if k=='A':
                    return 440
        return 440
    entry=verify(p,sig,decision,True)
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        for k in 'ABC':
            count=[0,0]
            net=[0.,0.]
            for x,y in zip(b[k],b['T']):
                if x['sell']==y['sell']:
                    continue
                start=int(x['day'])+p.first
                def rate(r,j):
                    h,t=divmod(int(r['sell']),54)
                    return p.open[start+h,j,t]/p.open[start,j,r['buy']]-1
                delta=np.mean([rate(x,j)-rate(y,j) for j in members[x['j']]])
                if np.isfinite(delta):
                    part=int(start>=p.first+p.split)
                    count[part]+=1
                    net[part]+=(x['net']-y['net']-x['debit']*delta)/100
            assert np.array_equal(count,v[k]['tracked'])
            assert np.allclose(net,v[k]['sector'],atol=1.e-6,rtol=0)
    p.prove_pairs=prove
    return entry


def verify346(p,sig):
    from fractions import Fraction
    def decision(p,k,i,j,lag,o,q,cost,cfg):
        if lag is not None:
            return 224
        if k=='U':
            return 440
        prev=p.close[i+3,:,45]
        curr=p.close[i+4,:,1]
        if k=='C':
            sample=[a>b for m,(a,b) in enumerate(zip(prev,curr)) if m!=j and np.isfinite(a+b)]
            if len(sample)<12 or not np.isfinite(prev[j]+curr[j]):
                return 224
            if sum(sample)>len(sample)//2 and prev[j]>curr[j]:
                return 278
            return 440
        a,b=p.market[i+3,45,3],p.market[i+4,1,3]
        if not np.isfinite(a+b):
            return 224
        if k=='A':
            return 440 if a>b else 224
        if not np.isfinite(prev[j]+curr[j]):
            return 224
        f=lambda t:Fraction(str(t))
        return 440 if b>a and f(curr[j])/f(prev[j])<f(b)/f(a) else 224
    entry=verify(p,sig,decision,True)
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        m=b['C']['sell']//54==5
        compare(p,b['C'][m],b['T'][m],v['C']['fifth'])
    p.prove_pairs=prove
    return entry


def verify364(p,sig):
    from audit import integer,amount
    def locate(d,j):
        m=np.flatnonzero(sig['Xsignal'][d+4:d+8,j])
        if m.size:
            t=d+4+int(m[0])
            return t,int(sig['Xentry'][t,j])
    def decision(p,k,i,j,lag,o,q,cost,cfg):
        if lag is not None:
            return 224
        d=i-p.first
        event=locate(d,j)
        if k=='U' or not event:
            return 440
        t,h=event
        if k=='B':
            return (t-d+1)*54+2
        if k=='C':
            close=p.close[t+p.first,j]
            if not np.isfinite(close[h+2]) or close[h+2]<close[h-1]:
                return 440
            h+=3
        return (t-d)*54+h+(cfg.delay if h!=46 else 0)
    entries=verify(p,sig,decision,True)
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        for k in 'ABCU':
            values=np.zeros((2,7),np.int64)
            for x in b[k][(b[k]['q']>0)&(b[k]['nday']==-1)]:
                d,j,q=int(x['day']),x['j'],int(x['q'])
                result=locate(d,j)
                if result:
                    t,h=result
                    y,=b['X'][(b['X']['day']==t)&(b['X']['j']==j)]
                    before=integer(amount(p.close[t+p.first,j,h-1],q,0))-x['debit']-integer(amount(x['o'],q,cfg.bp)/2000)
                    assert 54*d+int(x['sell'])>=54*t+h+cfg.delay
                    values[int(d>=p.split)]+=[1,before,x['net']-before,int(y['q']>0),y['net'],y['debit'],int(y['over_in'])]
            assert np.array_equal(v[k]['repeated'],values/[1,100,100,1,100,100,1])
    p.prove_pairs=prove
    return entries

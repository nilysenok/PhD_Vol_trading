"""Replay the eligible event independently from the first executed purchase onward."""
import numpy as np
from .verify_prices import assignment,standard,prepare,paired,movement,earliest_net


def verify(p,sig,decision,keys='ABCTF',fallback=None):
    h=assignment(p,standard)
    entries=prepare(p,sig,dict.fromkeys(keys,h),None)
    old=p.prove_pairs
    active={}
    def attempted(k,i,j,o,q,cfg):
        b=int(h[i,j])+cfg.delay
        levels=sorted(p.close[i,j,h[i,j]-9:h[i,j]-3])
        band=levels[0],(levels[2]+levels[3])/2,levels[-1]
        t=decision(p,k,i,j,b,o,q,cfg,band)
        active[k,i,j]=t
        if fallback:
            due=fallback(p,k,i,j,b,t,cfg)
        elif k=='F':
            due=51+cfg.delay
        else:
            due=0 if t<0 else t+1+cfg.delay
        if due:
            p.quick=due-cfg.delay
        return due>0
    p.attempted=attempted
    def check(b,v,cfg):
        old(b,v,cfg)
        for k,r in b.items():
            for a in r:
                idx=k,p.first+a['day'],a['j']
                assert a['trigger']==(active.pop(idx) if a['q'] else -1)
            if k in 'ABCT':
                x=r.copy()
                x['hit']=x['trigger']
                assert np.array_equal(v[k]['path'],movement(p,x,cfg))
            if k in 'ABC':
                paired(p,r,b['T'],v[k])
                paired(p,r,b['F'],v[k]['fixed'])
                early=earliest_net(r,p.split)-earliest_net(b['F'],p.split)
                total=r['net'].sum()-b['F']['net'].sum()
                assert [early/100,(total-early)/100]==v[k]['cash']
        assert not active
    p.prove_pairs=check
    return entries


def verify388(p,sig):
    def event(p,k,i,j,b,o,q,cfg,band):
        lo,mid,hi=band
        if k=='F':
            return -1
        inside=False
        for t in range(b,51):
            c=p.close[i,j,t]
            if ((k=='A' and c>=lo) or (k=='B' and c>hi) or
                (k=='T' and c>=mid) or (k=='C' and inside and lo<=c<=hi)):
                return t
            inside=lo<=c<=hi
        return -1
    return verify(p,sig,event)


def verify389(p,sig):
    from fractions import Fraction as F
    from audit import amount,integer
    def event(p,k,i,j,b,o,q,cfg,band):
        if k=='F':
            return -1
        mids=F(str(band[1]))
        start=amount(o,q,cfg.bp)
        pay=integer(start)+integer(start/2000)
        series=p.close[i,j]
        reached=-1
        for t in range(b,51):
            if not np.isfinite(series[t]):
                continue
            close=F(str(series[t]))
            if k in 'AT':
                if close>=(mids if k=='T' else (mids+F(str(o)))/2):
                    return t
                continue
            sale=amount(series[t],q,-cfg.bp)
            if integer(sale)-integer(sale/2000)>=pay:
                reached=t
                break
        if reached<0 or k!='C':
            return reached
        valid=np.where(np.isfinite(series[reached:51]))[0]+reached
        failed=np.flatnonzero(np.diff(series[valid])<=0)
        if len(failed):
            return valid[failed[0]+1]
        return 50 if valid[-1]==50 else -1
    entries=verify(p,sig,event)
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABCT':
            totals=np.zeros((2,4),np.int64)
            for x,y in zip(b[k],b['B']):
                if (y if k=='C' else x)['trigger']>=0:
                    t=totals[int(x['day']>=p.split)]
                    t[:2]+=[1,x['net']]
                    if x['net']<0:
                        t[2:]+=[1,x['net']]
            assert np.array_equal(totals/[1,100,1,100],v[k]['realized'])
    p.prove_pairs=prove
    return entries


def benefits(p,entries):
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        for k in 'ABC':
            check=np.zeros((2,4,3),np.int64)
            for x,y in zip(b[k],b['T']):
                if x['sell']==y['sell']:
                    continue
                a=check[int(x['day']>=p.split)]
                delta=x['net']-y['net']
                h=2 if delta<=0 else int(y['net']>=0)
                data=[1,y['net'],delta]
                a[h]+=data
                if x['hit']>x['trigger']>=0:
                    a[3]+=data
            assert np.array_equal(check/[1,100,100],v[k]['benefit'])
    p.prove_pairs=prove
    return entries


def verify390(p,sig):
    def event(p,k,i,j,b,o,q,cfg,band):
        if k in 'TF':
            return -1
        floor=band[0]
        threshold=p.close[i,j,b-cfg.delay-1] if k=='A' else floor
        needed=2 if k=='A' else 6
        count=0
        reached=False
        for t in range(b,51):
            if k=='C':
                z=p.close[i,j,t]
                if reached and z<floor:
                    return t
                reached|=z>=floor
            else:
                count=count+1 if p.high[i,j,t]<threshold else 0
                if count==needed:
                    return t
        return -1
    def due(p,k,i,j,b,t,cfg):
        if k=='F':
            return b+6
        return (51 if t<0 else t+1)+cfg.delay
    return benefits(p,verify(p,sig,event,fallback=due))


def verify391(p,sig):
    def event(p,k,i,j,b,o,q,cfg,band):
        if k=='F':
            return -1
        h=b-cfg.delay
        lo,mid,_=band
        if k=='B':
            ready=[(l,min(a)) for l,a in enumerate(p.close[i,:,h-9:h-3])
                   if j!=l and np.isfinite(a).all()]
        if k in 'AC':
            prices=p.market[i,h-9:h-3,3]
            if not np.isfinite(prices).all():
                return -1
            floor,_,a,r,_,_=sorted(prices)
        for t in range(b,51):
            close=p.close[i,j,t]
            if k=='T' and close>=mid:
                return t
            if k=='B' and close<lo:
                group=[p.close[i,l,t]<value for l,value in ready if np.isfinite(p.close[i,l,t])]
                if len(group)>=12 and sum(group)>len(group)//2:
                    return t
            if k in 'AC':
                last=p.market[i,t,3]
                if not last<floor:
                    continue
                if k=='A' and close<lo:
                    return t
                if k=='C' and close<mid and mid*last<=close*((a+r)/2):
                    return t
        return -1
    def due(p,k,i,j,b,t,cfg):
        return (51 if t<0 else t+1)+cfg.delay
    return benefits(p,verify(p,sig,event,fallback=due))


def bridge(p,entries):
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        for k in 'ABCF':
            sums=np.zeros((2,4),np.int64)
            for x,y in zip(b[k],b['T']):
                assert (x['day'],x['j'],x['q'],x['o'])==(y['day'],y['j'],y['q'],y['o'])
                change=x['net']-y['net']
                next_day=sum(x['future_net'])-sum(y['future_net'])
                sums[int(x['day']>=p.split)]+=[x['sell']!=y['sell'],change-next_day,next_day,x['early_miss']]
            assert np.array_equal(sums/[1,100,100,1],v[k]['bridge'])
    p.prove_pairs=prove
    return entries


def verify392(p,sig):
    def event(p,k,i,j,b,o,q,cfg,bounds):
        if k not in 'BC':
            return -1
        t=44 if k=='B' else 50
        return t if bounds[int(k=='C')]<=p.close[i,j,t] else -1
    def deadline(p,k,i,j,b,t,cfg):
        if t==50 or k=='F':
            return 0
        return (44 if k=='A' else t+1 if t>=0 else 51)+cfg.delay
    return bridge(p,verify(p,sig,event,fallback=deadline))


def verify393(p,sig):
    def event(p,k,i,j,b,o,q,cfg,band):
        c=p.close[i,j,50]
        if k not in 'AB' or not c<band[1]:
            return -1
        return 50 if k=='A' or band[0]<=c else -1
    def early(p,k,i,j,b,t,cfg):
        return 51+cfg.delay if k in 'ABF' and t==-1 else 0
    entries=bridge(p,verify(p,sig,event,fallback=early))
    def expected(k,i,j,o,q,cost,cfg,limit):
        if k=='A':
            f=h['A'][i-p.first,j]
            v=sorted(p.close[i,j,f-9:f-3])
            return 56 if p.close[i,j,50]<(v[2]+v[3])/2 else limit
        if k=='C':
            return 61+cfg.delay if p.close[i+1,j,0]>p.close[i+1,j,1] else 56
        return limit
    h=entries
    p.expected=expected
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        data=np.zeros((2,3,3),np.int64)
        for k,r in b.items():
            for a,x in zip(r,b['T']):
                state=-1
                if k=='C' and a['q']:
                    d,j=int(a['day']),a['j']
                    a0,a1=p.close[p.first+d+1,j,:2]
                    if np.isfinite(a0) and np.isfinite(a1):
                        state=int(a0>a1)
                    data[int(d>=p.split),state+1]+=[1,a['net'],a['net']-x['net']]
                assert a['morning']==state
                if a['early_miss']:
                    assert a['due']==62
        assert np.array_equal(data/[1,100,100],v['C']['state'])
    p.prove_pairs=prove
    return entries

"""Previous published balances, no joining across excluded observations."""
from collections import Counter
import math
import numpy as np
from flow7 import admit7,digest
from bank_forecast7 import measure

LABELS=('normal','late','strict','strict_late')
# A, directions T M O S, has3, prior directions T M S, two-step T M, log T change,
# share delta, age, interval, date t, weekday proxy, t-1, t-2, prior O direction.
N=20


def ordinary(day):
    return day.weekday()<5 and (day.day==25 or (day.day in (26,27) and day.weekday()==0))


def directions(u,v):
    _,p,m=u
    _,q,n=v
    def sign(z):
        return int(z>0)-int(z<0)
    num=n*p-m*q
    assert (q-n)*p-(p-m)*q==-num
    return sign(q-p),sign(n-m),sign((q-n)-(p-m)),sign(num)


def projection(view,dates,strict=False):
    feed=np.zeros((len(dates),N))
    seen=None
    stats=Counter()
    for i,day in enumerate(dates):
        if day<admit7.clock.FIRST:
            continue
        feed[i,16]=ordinary(day)
        pair=view(day,n=2,extra=strict)
        if not pair:
            stats['missing']+=1
            continue
        left,right=pair
        p,t,m=left
        q,u,w=right
        assert p<q<day and 0<=m<=t and 0<=w<=u and t>0 and u>0
        assert all(j.day!=1 and j.weekday()<5 for j in (p,q))
        if seen==q:
            stats['repeat']+=1
            continue
        assert seen is None or seen<q
        seen=q
        if max((day-q).days,(q-p).days)>4:
            stats['stale']+=1
            continue
        stats['pair']+=1
        feed[i,0]=1
        feed[i,1:5]=directions(left,right)
        feed[i,11:16]=math.log(float(u/t)),float((w*t-m*u)/(u*t)),(day-q).days,(q-p).days,q.toordinal()
        feed[i,17]=p.toordinal()
        triple=view(day,n=3,extra=strict)
        if not triple:
            continue
        assert triple[1:]==pair
        first=triple[0]
        assert first[0]<p and first[0].day!=1 and first[0].weekday()<5
        if (p-first[0]).days>4:
            continue
        a,b,c,z=directions(first,left)
        feed[i,5:11]=1,a,b,z,*directions(first,right)[:2]
        feed[i,18:]=first[0].toordinal(),c
        stats['triple']+=1
    return feed,dict(stats)


def late(feed,dates):
    result=np.zeros_like(feed)
    result[1:]=feed[:-1]
    result[:,16]=feed[:,16]
    for i in np.flatnonzero(result[:,0]):
        result[i,13]+=(dates[i]-dates[i-1]).days
    return result


def before(n,folder,view,dates,d,base):
    normal,stats=projection(view,dates)
    evidence=dict(family='bank',coverage=stats)
    if n in (327,328):
        strict,extra=projection(view,dates,True)
        feeds=dict(zip(LABELS,(normal,late(normal,dates),strict,late(strict,dates))))
        path=folder/'balance_masks.npz'
        with path.open('xb') as f:
            np.savez_compressed(f,days=list(map(str,dates)),**feeds)
        evidence.update(strict=extra,masks=digest(path),screens=measure(n,folder,d,base,dates,feeds))
    normal.setflags(write=False)
    return dict(evidence=evidence,features=dict(balances=normal))

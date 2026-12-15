"""K796. A common direction computed with the recipient entirely absent."""
from fractions import Fraction as F
from math import gcd,lcm
from itertools import combinations
from .queue792 import ZERO,sub,add,dot,statistics,hull,personal

CHANNELS='SLFB'


def direction(p):
    u,v=map(F,p)
    m=lcm(u.denominator,v.denominator)
    x,y=int(u*m),int(v*m)
    k=gcd(x,y) or 1
    return (x//k,y//k)


def contributions(parts):
    days=sorted({d for _,drop in parts for d in drop})
    raw=[[v]+[sub(v,delta.get(d,ZERO)) for d in days] for v,delta in parts]
    full=[(sum(x),sum(y)) for x,y in (zip(*t) for t in zip(*raw))]
    leave=[[sub(s,x) for s,x in zip(full,g)] for g in raw]
    people=[hull(row) for row in raw]
    s=hull(full)
    groups=[dict(S=s,L=hull(g),F=[g[0]]) for g in leave]
    for g in groups:
        g['B']=list(g['L'])
    for i,j in combinations(range(len(parts)),2):
        missing=hull(sub(t,x) for t,x in zip(leave[i],raw[j]))
        groups[i]['B'].extend(missing)
        groups[j]['B'].extend(missing)
    for g in groups:
        g['B']=hull(g['B'])
    return people,groups


def compare(h,local,n,nd,dist):
    stats,p,d=statistics(h,nd)
    w=direction(p)
    r=min(dot(w,x) for x in local)
    ok=int(r>0 and 2*r*r>n*n*dot(w,w))
    share=F(r*r,dot(w,w))/dist if r>0 else F()
    assert 0<=share<=1
    item=dict(n=n,vertices=len(h),w1=w[0],w2=w[1],r=r,num=d.numerator,den=d.denominator,
              source=stats['strict'],receiver=ok,transfer=ok*stats['strict'],
              share_num=share.numerator,share_den=share.denominator)
    return item,share,d


def describe(key,names,state,out):
    parts=[]
    ns=[]
    for j in range(len(names)):
        if state is None:
            rows=()
        else:
            i,raw,dates,y,f=state
            rows=tuple(a[i==j] for a in (raw,dates,y,f))
        live=rows and len(rows[0])>=22
        ns.append(len(rows[0]) if live else 0)
        if live:
            parts.append(personal(rows[0].tolist(),rows[1].astype('i8').tolist(),*rows[2:]))
        else:
            parts.append((ZERO,{}))
    people,groups=contributions(parts)
    recipients={k:set() for k in CHANNELS}
    shares={k:F() for k in CHANNELS}
    bad=dict.fromkeys(CHANNELS,0)
    active=bad.copy()
    possible=0
    for name,g,a,n in zip(names,groups,people,ns):
        dist=statistics(a,n)[2]
        possible+=int(dist>0)
        ds={}
        for k in CHANNELS:
            item,share,ds[k]=compare(g[k],a,n,sum(ns)-(0 if k=='S' else n),dist)
            if item['transfer']:
                recipients[k].add(name)
            active[k]+=int(ds[k]>0)
            bad[k]+=int(item['r']<0)
            shares[k]+=share
            out['detail'].append(dict(**key,ticker=name,channel=k,**item))
        assert ds['B']<=ds['L']<=ds['F']
    for k in CHANNELS:
        v=shares[k]
        yes=recipients[k]
        out['summary'].append(dict(**key,channel=k,ready=sum(n>=22 for n in ns),personal=possible,
            nonzero=active[k],conflicts=bad[k],transfer=len(yes),share_num=v.numerator,
            share_den=v.denominator,lostS=len(recipients['S']-yes),addedS=len(yes-recipients['S']),
            lostL=len(recipients['L']-yes),addedL=len(yes-recipients['L'])))


def gates(data):
    for (tag,h,k),t in data.groupby(['branch','h','channel']):
        q=t.block.str.contains('Q')
        ok=t.ready==17
        good=ok&(t.transfer>=9)
        wins=good[q].sum()
        success=int(good[~q].item())
        yield dict(branch=tag,h=h,channel=k,quarters=ok[q].sum(),wins=wins,outer=int(ok[~q].item()),
                   success=success,passed=int(wins*4>=3*q.sum() and success))

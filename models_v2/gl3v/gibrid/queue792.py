"""K795. Exact common, independent, and individual deletion geometry."""
from fractions import Fraction as F
import numpy as np
from .queue759 import even

UNIT=10**9
PREC=10**30
ZERO=(0,0)


def add(u,v):
    return u[0]+v[0],u[1]+v[1]


def sub(u,v):
    return u[0]-v[0],u[1]-v[1]


def dot(u,v):
    return u[0]*v[0]+u[1]*v[1]


def turn(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def hull(values):
    z=sorted(set(values))
    if len(z)<2:
        return z
    def chain(items):
        h=[]
        for x in items:
            while len(h)>1 and turn(h[-2],h[-1],x)<=0:
                h.pop()
            h.append(x)
        return h[:-1]
    return chain(z)+chain(reversed(z))


def closest(h):
    if len(h)==1:
        return h[0]
    edges=list(zip(h,h[1:]+h[:1]))
    if len(h)>=3 and min(turn(a,b,ZERO) for a,b in edges)>=0:
        return ZERO
    points=h[:]
    for a,b in edges:
        u=sub(b,a)
        t=-dot(a,u)
        q=dot(u,u)
        if 0<t<q:
            points.append(tuple(F(c*q+t*v,q) for c,v in zip(a,u)))
    return min(points,key=lambda x:dot(x,x))


def statistics(h,n):
    p=closest(h)
    d=F(dot(p,p))
    assert min(dot(p,x) for x in h)==d
    return dict(n=n,vertices=len(h),num=d.numerator,den=d.denominator,
                possible=int(d>0),strict=int(2*d>n*n)),p,d


def forces(values,rates):
    # Bound mean by rational endpoints before applying tie-to-even.
    n=len(values)
    lower=sum(PREC*a//b for a,b in values)
    exact=None
    for (a,b),(m,q) in zip(values,rates):
        def bound(k):
            return even(UNIT*m*(n*PREC*a-b*k),q*n*PREC*b)
        l,u=bound(lower),bound(lower+n)
        if l==u:
            yield l
        else:
            if exact is None:
                exact=sum(F(*x) for x in values)/n
            yield round(UNIT*F(m,q)*(F(a,b)-exact))


def personal(raw,days,y,f):
    if len(raw)<22:
        return ZERO,{}
    rates=[]
    for a,b in zip(y,f):
        t=1-F(float(a))/F(float(b))
        rates.append((t.numerator,t.denominator))
    cols=[[(u,UNIT+u) for u,v in raw],[(v,2*(UNIT+u)) for u,v in raw]]
    full=ZERO
    drop={}
    for x,z,d in zip(*(forces(c,rates) for c in cols),days):
        assert len(d)==len(set(d))==24
        full=add(full,(x,z))
        for t in d:
            drop[t]=add(drop.get(t,ZERO),(x,z))
    return full,drop


def panel(parts):
    full=ZERO
    changes={}
    people=[]
    for base,drops in parts:
        full=add(full,base)
        for t,v in drops.items():
            changes[t]=add(changes.get(t,ZERO),v)
        people.append(hull([base]+[sub(base,v) for v in drops.values()]))
    joint=[full]+[sub(full,v) for v in changes.values()]
    separate=[ZERO]
    for vertices in people:
        separate=hull(add(a,b) for a in separate for b in vertices)
    m=len(parts)
    allnames=hull((m*x,m*y) for h in people for x,y in h)
    return people,joint,dict(S=hull(joint),I=separate,P=allnames)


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
    people,joint,groups=panel(parts)
    ready=sum(n>=22 for n in ns)
    personal_count=certified=0
    for name,h,n in zip(names,people,ns):
        stats,_,_=statistics(h,n)
        personal_count+=stats['possible']
        certified+=stats['strict']
        out['detail'].append(dict(**key,ticker=name,**stats))
    lengths=[]
    for k,h in groups.items():
        stats,p,d=statistics(h,17*max(ns) if k=='P' else sum(ns))
        lengths.append(d)
        minima=[min(dot(x,p) for x in personal_h) for personal_h in people]
        val=dict(S=min(dot(x,p) for x in joint),I=sum(minima),P=17*min(minima))
        assert val['S']>=val['I']>=val['P'] and val[k]==d
        gap=F(val['S']-val['I'])
        out['summary'].append(dict(**key,channel=k,**stats,pos=sum(x>0 for x in minima),
            neg=sum(x<0 for x in minima),gap_num=gap.numerator,gap_den=gap.denominator,
            ready=ready,personal=personal_count,certified=certified))
    assert lengths[0]>=lengths[1]>=lengths[2]


def gates(data):
    for (tag,h,k),t in data.groupby(['branch','h','channel']):
        q=t.block.str.contains('Q')
        ok=t.ready==17
        good=ok&(t.strict==1)
        wins=good[q].sum()
        success=int(good[~q].item())
        yield dict(branch=tag,h=h,channel=k,quarters=ok[q].sum(),wins=wins,outer=int(ok[~q].item()),
                   success=success,passed=int(wins*4>=3*q.sum() and success))

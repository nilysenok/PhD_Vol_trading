"""K738. Exact integer geometry on a frozen initial panel."""
from itertools import combinations
import numpy as np
import pandas as pd

SCALE=10**6
SPECS=('main','split0','split1','rolling','disjoint')


def ratio(a,b):
    if b<=0:
        raise ValueError('denominator')
    return (1 if a>=0 else -1)*((2*abs(a)*SCALE+b)//(2*b))


def value(y,c):
    return ratio(22*y-c,22*y+c)


def initial(panel):
    a=panel.loc[panel.date.dt.year==2014,['date','ticker','rv']]
    if a.duplicated(['date','ticker']).any() or not (np.isfinite(a.rv)&(a.rv>=0)).all():
        raise ValueError('source')
    table=a.pivot(index='date',columns='ticker',values='rv').sort_index().sort_index(axis=1)
    if table.shape[1]!=17:
        raise ValueError('tickers')
    return table


def pairs(table):
    history=[[] for _ in range(17)]
    matrix=np.rint(table.to_numpy()*1.e12)
    dates=table.index.strftime('%Y-%m-%d')
    for t,row in enumerate(matrix):
        if (t+1<len(matrix) and min(map(len,history))>=44 and
                np.isfinite(matrix[t:t+2]).all()):
            cols=[]
            for h,y,z in zip(history,map(int,row),map(int,matrix[t+1])):
                c=sum(h[-22:])
                old=sum(h[-44:-22])
                rolling=c-h[-22]+y
                if min(c,old,rolling)<=0:
                    break
                cols.append((value(y,c),value(z,c),value(z,rolling),value(z,old)))
            if len(cols)==17:
                yield dates[t],dates[t+1],tuple(zip(*cols))
        for h,y in zip(history,row):
            if np.isfinite(y):
                h.append(int(y))


def event(a,f):
    first=[x>0 for x in a]
    last=[x>0 for x in f]
    k,m=sum(first),sum(last)
    z=sum(x and y for x,y in zip(first,last))
    shift=sum(x and last[i-1] for i,x in enumerate(first))
    lo,hi=max(0,k+m-17),min(k,m)
    if not lo<=z<=hi or not lo<=shift<=hi:
        raise ArithmeticError('width')
    return dict(k=k,m=m,z=z,shift=shift,lo=lo,hi=hi,excess=17*z-k*m)


def slope(x,y,m=1):
    n=len(x)
    den=n*sum(a*a for a in x)-sum(x)**2
    if den==0:
        return None
    return ratio(m*(n*sum(a*b for a,b in zip(x,y))-sum(x)*sum(y)),den)


def points(p,scheme):
    a=[row[2][0] for row in p]
    other=[row[2][dict(rolling=2,disjoint=3).get(scheme,1)] for row in p]
    out=[]
    for i in range(17):
        cols=[j for j in range(17) if i!=j]
        if scheme.startswith('split'):
            cols=cols[int(scheme[-1])::2]
        market=[sum(v[j] for j in cols) for v in a]
        b=slope(market,[v[i] for v in a],len(cols))
        l=slope([17*v[i]-sum(v) for v in a],[17*v[i]-sum(v) for v in other])
        if b is None or l is None:
            return None
        out.append((b,l))
    return out


def area(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def extreme(p,i):
    a=p[i]
    if p.count(a)>1:
        return False
    # A line along one of the boundary rays can be tilted to separate
    # precisely when all collinear rays point in the same direction.
    for b in p:
        if b==a:
            continue
        def forward(c):
            z=area(a,b,c)
            return z>0 or z==0 and (c[0]-a[0])*(b[0]-a[0])+(c[1]-a[1])*(b[1]-a[1])>0
        if all(forward(c) for c in p if c!=a):
            return True
    return False


def replica(p,i):
    t=p[i]
    best=None
    for j,k,h in combinations([u for u in range(len(p)) if u!=i],3):
        a,b,c=p[j],p[k],p[h]
        d=area(a,b,c)
        if not d:
            continue
        x=area(t,b,c)
        y=area(a,t,c)
        if d<0:
            x,y,d=-x,-y,-d
        z=d-x-y
        num=abs(x)+abs(y)+abs(z)
        if best is None or num*best[-2]<best[-1]*d:
            best=(j,k,h,x,y,z,d,num)
            if num==d:
                break
    if best is None:
        return None
    j,k,h,x,y,z,d,num=best
    if (x+y+z!=d or any(x*p[j][v]+y*p[k][v]+z*p[h][v]!=t[v]*d for v in (0,1))
            or extreme(p,i)!=(num>d)):
        raise ArithmeticError('certificate')
    return best


def profiles(names,p,scheme,part):
    coords=points(p,scheme) if len(p)>=22 else None
    for i,ticker in enumerate(names):
        row=dict(spec=scheme,part=part,n=len(p),ticker=ticker,b=None,l=None,
                 status='SHORT' if len(p)<22 else 'FLAT',j=None,k=None,h=None,
                 w1=None,w2=None,w3=None,den=None,num=None)
        if coords is not None:
            row['b'],row['l']=coords[i]
            row['status']='RANK'
            sol=replica(coords,i)
            if sol:
                j,k,h,x,y,z,d,n=sol
                row.update(status='OK',j=names[j],k=names[k],h=names[h],w1=x,w2=y,w3=z,den=d,num=n)
        yield row


def variants(p):
    for scheme in SPECS:
        yield scheme,'all',p
    half=len(p)//2
    yield 'main','first',p[:half]
    yield 'main','last',p[half+1:]
    for day in sorted({d for row in p for d in row[:2]}):
        yield 'main',day,[row for row in p if day not in row[:2]]

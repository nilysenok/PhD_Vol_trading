"""K739. Equal exposures, fixed and transferred contrasts on matured XP errors."""
from fractions import Fraction as F
from itertools import combinations
import numpy as np
from . import queue735 as q


def signal(table,days):
    matrix=np.rint(table.to_numpy()*1.e12)
    dates=table.index.to_numpy('datetime64[D]')
    if len(dates) and dates[-1]>=days[-1]:
        raise ValueError('future')
    bad=dates==np.datetime64('2015-01-20')
    irao=table.columns.get_loc('IRAO')
    occupied=bad&np.isfinite(matrix[:,irao])
    matrix[occupied,irao]=np.nan
    history=[[] for _ in range(17)]
    result={}
    for t,row in enumerate(matrix):
        if (t+1<len(matrix) and min(map(len,history))>=22 and
                np.isfinite(matrix[t:t+2]).all()):
            c=[sum(h[-22:]) for h in history]
            if min(c)>0:
                a=[q.value(int(y),b) for y,b in zip(row,c)]
                f=[q.value(int(y),b) for y,b in zip(matrix[t+1],c)]
                result[t+2]=q.event(a,f)['excess']
        for i,(h,y) in enumerate(zip(history,row)):
            if np.isfinite(y):
                h.append(int(y))
            elif i==irao and occupied[t]:
                # Disallow all bases containing the break.
                h.clear()
    return np.array([result.get(t,np.nan) for t in dates.searchsorted(days)])


def hull(p,i):
    out={}
    for j,k,h in combinations([u for u in range(len(p)) if u!=i],3):
        a,b,c=p[j],p[k],p[h]
        d=q.area(a,b,c)
        if not d:
            continue
        x=F(q.area(p[i],b,c),d)
        y=F(q.area(a,p[i],c),d)
        z=1-x-y
        if min(x,y,z)<0:
            continue
        w=[F(0)]*len(p)
        w[j],w[k],w[h]=x,y,z
        out.setdefault(tuple(w),(j,k,h))
    return list(out.items())


def dist(s,t):
    return sum(abs(a-b) for a,b in zip(s[0],t[0]))


def spread(menu):
    best=0
    pair=None
    for s,t in combinations(menu,2):
        d=dist(s,t)
        if d>best:
            best=d
            pair=s,t
            if d==2:
                break
    return pair


def fixed(p,i):
    j,k,h,x,y,z,d,n=q.replica(p,i)
    w=[F(0)]*len(p)
    w[j],w[k],w[h]=F(x,d),F(y,d),F(z,d)
    return tuple(w),(j,k,h)


def title(item,names):
    return '+'.join(names[j] for j in item[1])


def menus(p,names):
    rotated=p[-1:]+p[:-1]
    result=[]
    records=[]
    for i,name in enumerate(names):
        a=fixed(p,i)
        b=fixed(rotated,i)
        table=hull(p,i)
        pair=spread(table)
        result.append((a,b,table,pair))
        records.append(dict(ticker=name,size=len(table),main=title(a,names),rotated=title(b,names),
            glo=title(pair[0],names) if pair else None,ghi=title(pair[1],names) if pair else None,
            gd=float(dist(*pair)) if pair else None))
    return result,records


def sample(z,y,xp,v):
    if not (np.isfinite(xp)&(xp>0)).all():
        raise ValueError('xp')
    r=np.rint((y/xp)*1.e9)
    if not np.isfinite(r[np.isfinite(y)]).all():
        raise ValueError('ratio')
    return z,r,v


def pool(data,cut):
    if not data:
        return np.empty(0),np.empty((0,17)),np.empty((0,17),dtype='datetime64[D]')
    z,r,v=[np.concatenate(x,axis=0) for x in zip(*data)]
    if (v[np.isfinite(r)]>=cut).any() or np.isnat(v[np.isfinite(r)]).any():
        raise ValueError('maturity')
    return z,r,v


def sloped(block,exclude=None):
    z,r,v=block
    cols=[j for j in range(17) if j!=exclude]
    ok=np.isfinite(z)&np.isfinite(r[:,cols]).all(1)
    n=int(ok.sum())
    dates=v[ok][:,cols]
    last=str(dates.max()) if n else None
    shifted=int(np.any(dates!=dates[:,:1],axis=1).sum())
    a=list(map(int,z[ok]))
    b=sum(a)
    den=n*sum(x*x for x in a)-b*b
    if n<22 or not den:
        return n,last,shifted,None
    w=[n*x-b for x in a]
    slopes=[None]*17
    for j in cols:
        slopes[j]=F(sum(k*int(t) for k,t in zip(w,r[ok,j])),den*10**9)
    return n,last,shifted,slopes


def dot(item,g):
    return sum(y*x for y,x in zip(item[0],g) if y)


def mean(a):
    return sum(a,F(0))/len(a)


def display(row):
    return {k:float(v) if isinstance(v,F) else v for k,v in row.items()}


def study(names,menu,past,present):
    n,_,shifted,g=sloped(present)
    rows=[]
    for i,(real,false,table,pair) in enumerate(menu):
        ntrain,last,_,old=sloped(past,i)
        row=dict(ticker=names[i],ntrain=ntrain,last=last,actual=g[i] if g else None,
                 gapG=None,normG=None,elo=None,ehi=None,ed=None,width=None,gapE=None,normE=None,
                 personal=None,average=None,wrong=None)
        if pair and g:
            gap=dot(pair[1],g)-dot(pair[0],g)
            row.update(gapG=gap,normG=gap/dist(*pair))
        if old:
            row.update(personal=dot(real,old),average=mean([x for x in old if x is not None]),
                       wrong=dot(false,old))
            if pair:
                values=[dot(t,old) for t in table]
                lo,hi=min(values),max(values)
                if hi>lo:
                    low,high=table[values.index(lo)],table[values.index(hi)]
                    d=dist(low,high)
                    row.update(elo=title(low,names),ehi=title(high,names),ed=d,width=hi-lo)
                    if g:
                        gap=dot(high,g)-dot(low,g)
                        row.update(gapE=gap,normE=gap/d)
        rows.append(row)
    summary=dict(n=n,shifted=shifted,span=(max(g)-min(g))/2 if g else None,G=None,nonzero=None,
        E=None,plus=None,passedE=0,errP=None,errA=None,errW=None,winA=None,winW=None,passedA=0)
    gs=[abs(x['normG']) for x in rows if x['normG'] is not None]
    es=[x['normE'] for x in rows if x['normE'] is not None]
    if gs:
        summary.update(G=mean(gs),nonzero=sum(t!=0 for t in gs))
    if es:
        plus=sum(t>0 for t in es)
        passed=len(es)==sum(t[-1] is not None for t in menu) and 2*plus>len(es) and sum(es)>0
        summary.update(E=mean(es),plus=plus,passedE=int(passed))
    if g and all(t['personal'] is not None for t in rows):
        p,a,w=[[abs(x[key]-x['actual']) for x in rows] for key in ('personal','average','wrong')]
        wins=lambda t:sum(x<y for x,y in zip(p,t))
        passed=all(wins(t)>=9 and sum(p)<sum(t) for t in [a,w])
        summary.update(errP=mean(p),errA=mean(a),errW=mean(w),winA=wins(a),winW=wins(w),passedA=int(passed))
    return list(map(display,rows)),display(summary)

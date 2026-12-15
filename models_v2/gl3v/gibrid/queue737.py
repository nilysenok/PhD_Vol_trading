"""K740. Exact conditional contrasts and sensitivity to a single target date."""
from collections import defaultdict
from fractions import Fraction as F
import numpy as np
from . import queue735 as q,queue736 as prev


def flags(table,days):
    axis=table.index.to_numpy('datetime64[D]')
    if len(axis) and axis[-1]>=days[-1]:
        raise ValueError('future')
    y=np.rint(table.to_numpy()*1.e12)
    ok=np.isfinite(y)
    y[axis==np.datetime64('2015-01-20'),table.columns.get_loc('IRAO')]=np.nan
    positions=[np.flatnonzero(col) for col in ok.T]
    result=[]
    for t in axis.searchsorted(days):
        if t<24 or not np.isfinite(y[t-2:t]).all():
            result.append(None)
            continue
        a,b=[],[]
        for i,where in enumerate(positions):
            stop=where.searchsorted(t-2)
            hist=y[where[max(0,stop-22):stop],i]
            if len(hist)<22 or not np.isfinite(hist).all() or not (c:=sum(map(int,hist))):
                break
            a.append(int(q.value(int(y[t-2,i]),c)>0))
            b.append(int(q.value(int(y[t-1,i]),c)>0))
        result.append((a,b) if len(a)==17 else None)
    return result


def four(a,b,r):
    cells=defaultdict(list)
    for i,x in enumerate(r):
        cells[a[i],b[i]].append(x)
    if len(cells)<4:
        return None
    return sum(F(sum(v),len(v)*10**9)*(1 if h==k else -1) for (h,k),v in cells.items())


def make(a,b,r,beta):
    event=q.event(a,b)
    k,m=event['k'],event['m']
    x=event['excess'],17*event['shift']-k*m
    center=[17*t-sum(beta) for t in beta]
    load=F(17*sum(t*y for t,y in zip(center,r)),1000*sum(t*t for t in center))
    return (k,m),x,{'C':F(sum(r),17*10**9),'B':load},(four(a,b,r),four(a,b[-1:]+b[:-1],r))


def rel(a,b):
    return F(a,b) if b else None


def decompose(obs,key,shift):
    groups=defaultdict(list)
    for state,z,response,_ in obs:
        groups[state].append((z[shift],response[key]))
    def calc(rows):
        n=len(rows)
        x=sum(a for a,b in rows)
        y=sum(b for a,b in rows)
        return (sum(a*a for a,b in rows)-F(x*x,n),
                sum(a*b for a,b in rows)-F(x*y,n),F(x,n),F(y,n))
    tx,ty,u,v=calc([z for items in groups.values() for z in items]) if obs else (0,0,0,0)
    wx=wy=bx=by=used=count=0
    for items in groups.values():
        x,y,h,j=calc(items)
        wx+=x
        wy+=y
        bx+=len(items)*(h-u)**2
        by+=len(items)*(h-u)*(j-v)
        if x:
            used+=len(items)
            count+=1
    if tx!=wx+bx or ty!=wy+by:
        raise ArithmeticError('partition')
    return dict(total=rel(ty,tx),within=rel(wy,wx),share=rel(wx,tx),inpart=rel(wy,tx),
                outpart=rel(ty-wy,tx),groups=count,rows=used)


def product(obs):
    parts=[]
    values={}
    for k in ('C','B'):
        a,b=[decompose(obs,k,s) for s in (0,1)]
        parts.extend(dict(signal=k,shift=j,**d) for j,d in enumerate((a,b)))
        ok=all(d['rows']>=22 and d['groups']>=2 for d in (a,b))
        values[k]=dict(full=None,common=None,base=a['within'],control=b['within'],support=int(ok))
    full=sum(v[3][0] is not None for v in obs)
    common=[v[3] for v in obs if None not in v[3]]
    means=[prev.mean(y) for y in zip(*common)] if common else [None,None]
    values['I']=dict(full=full,common=len(common),base=means[0],control=means[1],support=int(len(common)>=22))
    for val in values.values():
        x,y=val['base'],val['control']
        val['delta']=x-y if x is not None and y is not None else None
    return parts,values


def sign(x):
    return (x>0)-(x<0)


def study(obs,dates):
    if len(obs)!=len(dates):
        raise ValueError('dates')
    parts,main=product(obs)
    removals=[]
    for day in sorted(set().union(*dates)):
        _,small=product([o for o,stamps in zip(obs,dates) if day not in stamps])
        removals.append((day,small))
    summary=[]
    for key,v in main.items():
        pairs=[(d,r[key]['delta']) for d,r in removals if r[key]['delta'] is not None]
        low=min(pairs,key=lambda q:q[1]) if pairs else (None,None)
        high=max(pairs,key=lambda q:q[1]) if pairs else (None,None)
        change=None if v['delta'] is None else sum(sign(x)!=sign(v['delta']) for _,x in pairs)
        passed=(v['support'] and v['delta'] is not None and v['delta']>0 and v['base']>0 and
                len(pairs)==len(removals) and low[1] is not None and low[1]>0)
        summary.append(dict(signal=key,n=len(obs),**v,dates=len(removals),undefined=len(removals)-len(pairs),
            changes=change,minimum=low[1],firstmin=low[0],maximum=high[1],firstmax=high[0],passed=int(passed)))
    return list(map(prev.display,parts)),list(map(prev.display,summary))

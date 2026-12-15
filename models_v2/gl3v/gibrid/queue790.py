"""K793. Pair contrasts on historical data, no issued forecast."""
from collections import defaultdict
from fractions import Fraction
import numpy as np
from . import queue789 as previous

CHANNELS='UAEGI'
FACT=22*10**20


def measurements(panel,inputs):
    z=previous.records(panel,inputs)
    result={}
    for name,g in panel.groupby('ticker',sort=True):
        dates,grid,daily=previous.price_grid(inputs[name])
        d=g.date.to_numpy('datetime64[D]')
        ix=dates.searchsorted(d)
        L=previous.prior(d,[daily[j] for j in ix],name)
        items=[]
        for t,j,den,(ok,m,R,C) in zip(d,ix,L,z[g.index].tolist()):
            if not ok:
                items.append(None)
                continue
            row=grid[j].tolist()
            P=2*sum(u*v for u,v in zip(row,row[1:]) if previous.NA not in (u,v))
            assert t!=previous.BROKEN and previous.even(22*10**9*P,den)==C
            items.append((m,R,C,P,den))
        result[name]=(d,items)
    return z,result


def feature(d,items,s,f):
    k=int(d.searchsorted(s))
    if not k or items[k-1] is None:
        return None
    t=d[k-1]
    assert t<s and np.isfinite(f) and f>0
    m,R,C,P,L=items[k-1]
    state=(m,R>10**9,FACT*Fraction(float(f))>L,s-t>np.timedelta64(1,'D'))
    return (t,state,C,P,L)


def target(obj,y,f,t):
    d,state,C,P,L=obj
    Y=Fraction(float(y))
    assert Y>0
    y0=round(10**12*Y)
    a=round(10**9*FACT*Y/L)
    e=round(10**9*(Y/Fraction(float(f))-1))
    return d,t,state,((P,y0),(C,a),(C,e),(C,e-a),(C,e))


def pairs(rows,j):
    groups=defaultdict(list)
    for d,t,key,values in rows:
        groups[key if j==4 else None].append((d,t,*values[j]))
    total=count=0
    touched=defaultdict(int)
    for g in groups.values():
        n=len(g)
        a=sum(x for _,_,x,y in g)
        b=sum(y for _,_,x,y in g)
        v=sum(x*y for _,_,x,y in g)
        total+=n*v-a*b
        count+=n*(n-1)//2
        ends={}
        for d,t,x,y in g:
            contribution=n*x*y-x*b-a*y+v
            for day in [d,t]:
                touched[day]+=contribution
                if day in ends:
                    u,w=ends[day]
                    touched[day]-=(x-u)*(y-w)
                    ends[day]=None
                else:
                    ends[day]=(x,y)
    return count,total,touched


def sign(x):
    return int(x>0)-int(x<0)


def summary(key,records,out):
    tests={}
    for j,k in enumerate(CHANNELS):
        mass=defaultdict(int)
        sums=[]
        support=True
        count=0
        for name,(origins,rows) in records.items():
            n,v,touched=pairs(rows,j)
            for day,a in touched.items():
                mass[day]+=a
            count+=n
            sums.append(v)
            support &= n>=22 and len(rows)>=22
            out['detail'].append(dict(**key,ticker=name,channel=k,origins=origins,n=len(rows),pairs=n,D=v))
        D=sum(sums)
        raw=sign(D)*int(support)
        pos=sum(x>0 for x in sums)
        neg=sum(x<0 for x in sums)
        dates=sorted(mass)
        dd=[D-mass[d] for d in dates]
        dn=[D-x for x in sums]
        def extreme(fn):
            if not dd:
                return 0,''
            w=fn(dd)
            return w,str(dates[dd.index(w)])
        lo,dt=extreme(min)
        hi,et=extreme(max)
        same=all(sign(x)==raw for x in dd+dn)
        stable=raw if same and (pos if raw>0 else neg)>=9 else 0
        out['summary'].append(dict(**key,channel=k,pairs=count,D=D,min_day=lo,max_day=hi,
             first_min=dt,first_max=et,min_name=min(dn),max_name=max(dn),pos=pos,neg=neg,
             ready=int(support),raw=raw,stable=stable))
        tests[k]=sums+[D]+dd+dn
    assert tests['E']==[a+b for a,b in zip(tests['A'],tests['G'])]


def gates(a):
    for (tag,h,k),t in a.groupby(['branch','h','channel']):
        q=t.block.str.contains('Q')
        res=dict(branch=tag,h=h,channel=k,quarters=int(t.loc[q,'ready'].sum()),
                 outer=t.loc[~q,'ready'].item())
        for field in ('raw','stable'):
            v=t.loc[~q,field].item()
            count=int((t.loc[q,field]==v).sum()) if v else 0
            res.update({field:v,field+'_wins':count,field+'_pass':v if count*4>=3*q.sum() else 0})
        yield res

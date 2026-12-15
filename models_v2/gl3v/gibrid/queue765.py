"""K768. Angular moments on fixed separated and adjacent intraday pairs."""
from collections import defaultdict
import numpy as np
from .queue759 import UNIT as U,BROKEN,even
from .queue762 import NA,price_grid,prior
from . import bv558 as a,parts522 as q

PART='double single c d z w wc wd wz cov concentration'.split()
NAMES=['n','f','m']+PART+['a_'+k for k in PART]+['s','s12','sc','sc12','se','se12','peer']
KEYS='lsw'
POS=[7,25,12]


def pair(x,y,f):
    p=x*x
    q=y*y
    energy=p+q
    den=energy*energy or 1
    num=den-8*p*q
    c=even(num*U,den)
    d=even((2*num*num-den*den)*U,den*den)
    w=even(f*10**8*U,f*10**8+550*energy) if f>0 else 0
    return c,d,2*c-d-U,w,energy


def average(values):
    return even(sum(values),len(values))


def cov(x,y,m=1):
    n=len(x)
    assert n==len(y)
    return even(n*sum(a*b for a,b in zip(x,y))-sum(x)*sum(y),U*m*n*n)


def partition(pairs,f):
    n=len(pairs)
    c,d,z,w,e=map(list,zip(*(pair(x,y,f) for x,y in pairs)))
    total=sum(e)
    concentration=even(U*sum(v*v for v in e),total*total) if total else 0
    meanprod=[even(sum(a*b for a,b in zip(t,w)),U*n) for t in (c,d,z)]
    fields=[e.count(0),sum((x==0)!=(y==0) for x,y in pairs)]
    fields+=list(map(average,(c,d,z,w)))+meanprod+[cov(w,z),concentration]
    assert len(fields)==11 and all(abs(v)<=U for v in c+d+w)
    profile=(z,c,[even(U*v,total) for v in e] if total else [0]*n)
    return fields,profile


def local(grid,f):
    separated=[]
    adjacent=[]
    for j in range(0,48,4):
        r=grid[j:j+4]
        if NA not in r:
            x,y,z,t=r
            separated.extend(((x,z),(y,t)))
            adjacent.extend(((x,y),(z,t)))
    n=len(separated)
    if n==0:
        return [0]*25,None
    own,profile=partition(separated,f)
    other,_=partition(adjacent,f)
    return [n,int(f>0),0]+own+other,profile if n==24 else None


def day(values):
    profiles=[p for _,p in values.values() if p is not None]
    totals=[[sum(x) for x in zip(*(p[k] for p in profiles))] for k in range(3)]
    result={}
    for name,(own,p) in values.items():
        fields=own.copy()
        m=len(profiles)-1 if p is not None else 0
        fields[2]=m
        if m>=9:
            for j,x in enumerate(p):
                other=[a-b for a,b in zip(totals[j],x)]
                fields.extend((cov(x,other,m),cov(x,other[12:]+other[:12],m)))
                if not j:
                    peer=even(sum(other),24*m)
            fields.append(peer)
        else:
            fields.extend([0]*7)
        assert len(fields)==len(NAMES)==32
        result[name]=fields
    return result


def records(panel,inputs):
    days=defaultdict(dict)
    for name,g in panel.groupby('ticker',sort=True):
        frame=inputs[name]
        ref=g.set_index('date')
        own=a.rebuild(frame)
        if not ref.index.equals(own.index) or q.different(own.rv,ref.rv).any():
            raise ValueError('RV')
        dates,z,_=price_grid(frame)
        d=ref.index.to_numpy('datetime64[D]')
        fv=prior(d,np.rint(g.rv.to_numpy()*1.e12).astype('i8').tolist(),name)
        ix=dates.searchsorted(d)
        assert np.array_equal(dates[ix],d)
        for t,k,f,loc in zip(d,ix,fv,g.index):
            if t!=BROKEN:
                days[t][loc]=local(z[k].tolist(),f)
    matrix=np.zeros((len(panel),32),dtype='<i8')
    for data in days.values():
        for i,row in day(data).items():
            matrix[i]=row
    return matrix


def query(panel,rows,s):
    out=np.zeros((len(s),17,len(NAMES)),dtype='<i8')
    for j,(name,g) in enumerate(panel.groupby('ticker',sort=True)):
        d=g.date.to_numpy('datetime64[D]')
        idx=d.searchsorted(s)-1
        keep=idx>=0
        assert (d[idx[keep]]<s[keep]).all()
        out[keep,j]=rows[g.index[idx[keep]]]
    return out

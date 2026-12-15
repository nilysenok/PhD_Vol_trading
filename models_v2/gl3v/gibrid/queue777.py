"""K780. Feedback on a personal time axis. All inputs at a single origin."""
from fractions import Fraction
import numpy as np
from .queue759 import UNIT as U,BROKEN

KEYS='fsl'
H=(1,5,22)


def row(origin,values,rv):
    b,a,c,d=map(lambda x:Fraction(float(x)),values)
    if min(b,a,c,d)<=0:
        raise ValueError('denominator')
    f=b/a
    z=[origin+1,U]+[round(U*t) for t in (f,f*(a-c)/(a+c),f*(c-d)/(c+d),Fraction(float(rv))/b)]
    if not z[-1]>0 or max(map(abs,z))>=2**63:
        raise ValueError('receipt range')
    return z


def determinant(g):
    # Fraction-free Bareiss elimination on a positive semidefinite Gram.
    a=[t.copy() for t in g]
    past=1
    for i in range(len(a)-1):
        p=a[i][i]
        if not p:
            return 0
        assert p>0
        for j in range(i+1,len(a)):
            for k in range(i+1,len(a)):
                a[j][k],r=divmod(a[j][k]*p-a[i][k]*a[j][i],past)
                assert not r
        past=p
    assert a[-1][-1]>=0
    return a[-1][-1]


def rank(values):
    if not values:
        return [0]*3
    x=list(zip(*values))
    g=[[sum(a*b for a,b in zip(u,v)) for u in x] for v in x]
    result=[]
    prev=g[0][0]
    for k in (2,3,4):
        det=determinant([r[:k] for r in g[:k]])
        result.append(int(prev>0 and det>prev*len(values)*U))
        prev=det
    return result


def keys(n,ok,h):
    forward={j+h for j in range(n-h) if ok[j+h]}
    reverse={v for v in range(h,n) if ok[v]}
    assert forward==reverse
    return forward


def receipts(dates,name,rv,issue):
    ix=np.flatnonzero(np.isfinite(rv))
    ok=(rv[ix]>0)&~((name=='IRAO')&(dates[ix]==BROKEN))
    rows=np.zeros((len(dates),6),dtype='<i8')
    for v in range(1,len(ix)):
        if ok[v]:
            j,t=ix[v-1],ix[v]
            assert dates[j]<dates[t]
            rows[t]=row(int(j),issue[j],rv[t])
    return ix,ok,rows


def state(ix,ok,rows,t):
    n=int(ix.searchsorted(t))
    known=[keys(n,ok,h) for h in H]
    allv=set.union(*known)
    fields=[n,int(ok[:n].sum()),*map(len,known),len(allv)]
    windows=[]
    for lo,hi in ((1,21),(22,42)):
        v={q for q in range(max(1,n-hi),n-lo+1) if ok[q]}
        assert v<=known[0]
        windows.append(v)
        fields.extend((len(v),len(v&known[2]),len(v&known[1]),len(v-known[2])))
    assert not windows[0]&windows[1]
    obs=rows[ix[sorted(windows[0])]]
    assert np.all(obs[:,0]>0) and np.all(obs[:,0]<=t)
    return fields+rank(obs[:,1:5].tolist()),known


def build(dates,names,rv,issue,times):
    results=np.empty((len(times),len(names),17),dtype='<i8')
    codes=np.empty((len(dates),len(names),6),dtype='<i8')
    for j,name in enumerate(names):
        ix,ok,rows=receipts(dates,name,rv[:,j],issue[:,j])
        codes[:,j]=rows
        for l,t in enumerate(times):
            results[l,j]=state(ix,ok,rows,t)[0]
    return results,codes


def flags(x):
    return (x[...,14:]==1)&((x[...,6]>0)&(x[...,10]>0))[...,None]


def coverage(valid):
    count=valid.sum(axis=0)
    return int(valid.any(axis=1).sum()),int((count>0).sum()),int(count.min())

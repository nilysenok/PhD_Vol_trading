"""Recognise only completed weekly turns inside the quarter."""
import numpy as np
from .rules224 import GROUPS,PAIRS,MATCH,past_window,build,detail
from .rules225 import checks,FILES as PRIOR

FILES=(*PRIOR,'rules225.py')


def sequence(v):
    peaks=[i for i in range(1,len(v)-1) if v[i-1]<v[i]>v[i+1]]
    lows=[i for i in range(1,len(v)-1) if v[i-1]>v[i]<v[i+1]]
    prior=[j for j in lows if peaks and j<peaks[-1]]
    a=len(prior)>=2 and v[prior[-1]]>v[prior[-2]]
    pairs=[]
    for i,end in zip(peaks,peaks[1:]+[len(v)]):
        j=next((x for x in lows if i<x<end),None)
        if j is not None:
            pairs.append((v[i],v[j]))
    b=False
    if len(pairs)>=2:
        (p,q),(r,s)=pairs[-2:]
        b=v[-1]>max(p,r) and s/r>q/p
    top=v[0]
    active=False
    count=0
    for value in v[1:]:
        if value<top:
            active=True
        else:
            count+=int(active)
            active=False
            top=value
    return a,b,count>=2


def rules(p):
    w=past_window(p.close[:,:,45],61)
    d=np.isfinite(w).all(2)&(w[:,:,-1]>w[:,:,0])
    a,b,c=[np.zeros_like(d) for _ in range(3)]
    for i,j in zip(*np.where(d)):
        a[i,j],b[i,j],c[i,j]=sequence(w[i,j,::5])
    return build(p,(a,b,c,d))

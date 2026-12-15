"""K753. Reclassify fixed personal histories at today's information set."""
from bisect import bisect_left, bisect_right
from fractions import Fraction
import numpy as np

PAIRS=('AD','AM','DM','AH','DH','MH')
IDX=[tuple('ADMH'.index(c) for c in pair) for pair in PAIRS]


def market(raw):
    a=np.zeros((len(raw),3),dtype='<i8')
    for j,row in enumerate(raw):
        ids=np.flatnonzero(row[:,0]>0)
        values=sorted(int(row[k,1]) for k in ids)
        n=len(ids)
        if n and values[0]<=0:
            raise ValueError('incomplete')
        a[j]=n,sum(1<<int(k) for k in ids),0 if n<9 else values[n//2]+values[(n-1)//2]
    return a


def count(x):
    return bin(x).count('1')


class Rank:
    def __init__(self,y,units):
        points=sorted((Fraction(q,u),j) for j,(q,u) in enumerate(zip(y,units)))
        self.val=[t[0] for t in points]
        self.high=[0]*(len(points)+1)
        for t in range(len(points)-1,-1,-1):
            self.high[t]=self.high[t+1] | (1<<points[t][1])
        self.order=[t[1] for t in points]

    def split(self,D,u):
        k=2*int(D)//22
        boundary=Fraction(2*k+1,2*int(u))
        return (bisect_left if k%2 else bisect_right)(self.val,boundary)

    def above(self,D,u):
        return self.high[self.split(D,u)]


def masks(y,d,m):
    scores=[Rank(y,a) for a in ([1]*len(y),d,m)]
    fixed=sum(1<<j for j,(q,b) in enumerate(zip(y,d)) if 22*q>2*b)
    return scores,fixed


def personal(rows,base,index,tape,cut):
    s,v,i,raw,data=rows
    if not ((s<v)&(v<cut)).all():
        raise ValueError('not mature')
    m=np.array([tape[t] for t in s],dtype=np.int64)
    keep=(i==index)&(m>0)
    if len(np.unique(v[keep]))!=keep.sum():
        raise ValueError('repeated date')
    return tuple([int(z) for z in col[keep]] for col in
                 (data[:,-1],raw[:,int(base=='R')],m))


def classify(rows,base,raw,tape,cut):
    out=np.zeros((*raw.shape[:2],11),dtype='<i8')
    med=market(raw)[:,2]
    for i in range(17):
        y,d,m=personal(rows,base,i,tape,cut)
        ranks,old=masks(y,d,m)
        for j in np.flatnonzero((med>0)&(raw[:,i,0]>0)):
            D=int(raw[j,i,int(base=='R')])
            bits=[r.above(D,u) for r,u in zip(ranks,(1,D,med[j]))]+[old]
            out[j,i]=[len(y)]+list(map(count,bits))+[count(bits[a]^bits[b]) for a,b in IDX]
    return out


def eligible(data,minimum=5):
    n=data[...,0]
    high=data[...,1:5]
    return (n>=22)&(high.min(-1)>=minimum)&(n-high.max(-1)>=minimum)


def summarize(data,ready):
    rows=data[eligible(data)]
    stats=dict(requests=len(data),ready=int(ready.sum()),n=data[:,0].max())
    stats.update({'l'+str(k):eligible(data,k).sum() for k in (1,5,22)})
    stats.update(zip('ADMH',data[:,1:5].sum(0)))
    for k,(a,b) in enumerate(IDX):
        z=rows[:,5+k]
        same=rows[:,1+a]==rows[:,1+b]
        stats[PAIRS[k]+'_days']=(z>0).sum()
        stats[PAIRS[k]+'_sum']=z.sum()
        stats[PAIRS[k]+'_equal']=((z>0)&same).sum()
    return stats

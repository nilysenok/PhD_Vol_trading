"""Generate past-only arrival tapes. No evaluation labels are inputs."""
from collections import deque
import numpy as np
from .experiment import NAMES,require


def tape(source,s,h):
    n=len(s)
    src=np.full((n,17),-1,dtype=int)
    seen=np.zeros((n,17))
    gap=np.zeros((n,17))
    for j,k in enumerate(NAMES):
        d,z=source[k]
        pos=0
        due=deque()
        for i,day in enumerate(s):
            while pos<len(d) and d[pos]<day:
                if due and due[0][0]==pos:
                    _,row=due.popleft()
                    if z[pos,0]>0:
                        require(src[i,j]==-1,'TWO_ARRIVALS')
                        src[i,j]=row
                        seen[i,j]=z[pos,0]
                slot=s[:i].searchsorted(d[pos])
                if slot<i and s[slot]==d[pos]:
                    due.append((pos+h,slot))
                pos+=1
            if pos:
                gap[i,j]=z[pos-1,1]
    return dict(origin=src,seen=seen,boundary=gap)


def independent(source,s,h):
    take=np.full((len(s),17),-1,dtype=int)
    rv=np.zeros_like(take,dtype=float)
    b=np.zeros_like(rv)
    for col,name in enumerate(NAMES):
        dates,bar=source[name]
        loc=dates.searchsorted(s)-1
        b[loc>=0,col]=bar[loc[loc>=0],1]
        orig,ind,idx=np.intersect1d(s,dates,return_indices=True)
        for j,k in zip(ind,idx):
            if k+h<len(dates) and bar[k+h,0]>0:
                t=s.searchsorted(dates[k+h],side='right')
                if t<len(s):
                    require(t>j and take[t,col]<0,'AMBIGUOUS')
                    take[t,col]=j
                    rv[t,col]=bar[k+h,0]
    return dict(origin=take,seen=rv,boundary=b)


def certified(source,s,h):
    a=tape(source,s,h)
    ref=independent(source,s,h)
    m=len(s)//2
    short={k:(d[d<s[m]],q[d<s[m]]) for k,(d,q) in source.items()}
    copy={k:(d,q.copy()) for k,(d,q) in source.items()}
    for d,q in copy.values():
        q[d>=s[m]]*=4.125
    for part in (ref,tape(short,s[:m],h),tape(copy,s,h)):
        length=m if part is not ref else len(s)
        for k,r in part.items():
            np.testing.assert_array_equal(a[k][:length],r[:length])
    return a

"""K816. Conditional geometry of two four-block measurements."""
from functools import lru_cache
from itertools import permutations
import numpy as np
from .queue811 import BAD, grid

W=(-3,-1,1,3)


def dot(a,b):
    return sum(i*j for i,j in zip(a,b))


def rank(z):
    return tuple(sum(int(x>y)-int(x<y) for y in z) for x in z)


def residual(a):
    t=dot(a,W)
    v=tuple(20*x-t*w for x,w in zip(a,W))
    assert dot(v,W)==sum(v)==0
    return v


def similarity(A,C):
    i=dot(A,C)
    j=dot(A[:3],C[1:])-dot(C[:3],A[1:])
    assert 5*i*i+4*j*j==5*dot(A,A)*dot(C,C) and abs(i)<=8000
    return i,j


@lru_cache(None)
def geometry(a,c):
    A=residual(a)
    i,j=similarity(A,residual(c))
    pairs=[similarity(A,residual(b)) for b in sorted(set(permutations(c))) if dot(b,W)==dot(c,W)]
    first=[x for x,_ in pairs]
    second=[y for x,y in pairs if x==i]
    assert len(second)>0 and all(abs(y)==abs(j) for y in second)
    return (i,j,len(first),len(second),max(first)-min(first),len(first)*i-sum(first),
            max(second)-min(second),len(second)*j-sum(second))


def time_range(u,v):
    U,V=sum(map(abs,u)),sum(map(abs,v))
    g=[V*y-U*x for y,x in zip(u,v)]
    free=[z for z,x in zip(g,v) if x==0]
    return sum(map(abs,g)),sum(g),sum(map(abs,free)),sum(free)


def energy(x):
    o,h,l,c,_=np.moveaxis(x,-1,0)
    active=(np.isfinite(x[...,:4])&(x[...,:4]>0)).all(axis=-1)
    active&=(l<=np.minimum(o,c))&(h>=np.maximum(o,c))
    o,h,l,c=(a[active] for a in (o,h,l,c))
    p=np.log(c/o)**2
    q=np.log(h/o)*np.log(h/c)+np.log(o/l)*np.log(c/l)
    key=np.rint(1.e12*np.column_stack((p,q)))
    assert np.isfinite(key).all() and (key>=0).all() and (key<1.e15).all()
    z=np.full((*active.shape,2),-1,dtype='<i8')
    z[active]=key.astype('<i8')
    return z


def personal(axis,bars,s):
    if (np.diff(axis)<=np.timedelta64(0,'D')).any():
        raise ValueError('axis')
    e=energy(grid(bars,axis))
    f=np.zeros((len(s),24),dtype='<i8')
    f[:,0]=-1
    for row,i in zip(f,axis.searchsorted(s)):
        if i:
            row[0]=axis[i-1].astype('i8')
        if i<20 or BAD in axis[i-20:i]:
            continue
        z=e[i-20:i]
        common=(z[:,:,0]>=0).all(0)
        row[1]=1
        row[2]=sum(1<<int(j) for j in np.flatnonzero(common))
        if common.sum()<24:
            continue
        row[1]=2
        p,q=z[:,common].reshape(4,5,-1,2).sum((1,2)).T
        row[3:7],row[7:11]=p,q
        row[11:19]=geometry(rank(p),rank(q))
        early=np.flatnonzero((common&common[::-1])[:25])
        v,u=(z[:,50-early]-z[:,early]).reshape(-1,2).T.tolist()
        row[19:23]=[(x>0)-(x<0) for x in time_range(u,v)]
        row[23]=len(early)
    return f


def summarize(rows):
    live=rows[rows[:,1]==2]
    d=dict(days=len(rows),cold=int((rows[:,1]==0).sum()),short=int((rows[:,1]==1).sum()),
           live=len(live),slots=sum(bin(x).count('1') for x in live[:,2]),
           mirror=live[:,23].sum(),kp=live[:,13].sum(),kl=live[:,14].sum(),
           movable=(live[:,13]>1).sum(),ambiguous=(live[:,14]>1).sum(),
           flat=((live[:,11]==0)&(live[:,12]==0)).sum())
    answer=[]
    for label,idx in [('X',15),('L',17),('T',21),('F',19)]:
        w,x=live[:,idx:idx+2].T
        assert np.all((w>0)|(x==0))
        ok,up,down,zero=[int(a.sum()) for a in (w>0,x>0,x<0,(w>0)&(x==0))]
        assert up+down+zero==ok
        d.update({label+k:v for k,v in zip(('free','plus','minus','zero'),(ok,up,down,zero))})
        answer.append(len(live)>=22 and ok>=2 and min(up,down)>0)
    return d,np.array(answer[:3])

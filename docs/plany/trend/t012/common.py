from rules1 import apply_days,edges,monthly
from control import np,pd,T


def pairs(f,score):
    w=f.seat.astype(float)
    count=0
    for i in np.flatnonzero(f.reset&f.row):
        j=np.array([k for k in f.rank[i-1].argsort() if f.seat[i,k]],int)
        if len(j)<2:continue
        s=score(i,j)
        if s is None or not np.isfinite(s).all() or np.ptp(s)==0:continue
        w[f.start==i,j[np.argmax(s)]]=1.5
        w[f.start==i,j[np.argmin(s)]]=.5
        count+=1
    return apply_days(f,w),dict(months=count)


def episodes(f,modify):
    pos={}
    for j,t in enumerate(T):
        b=f.m.bars['H1'][t]
        day=b.cal[b.didx]
        v=f.base[t].copy()
        a,e=edges(v)
        for i,k in zip(a,np.r_[e,len(v)]):
            modify(v,b,day,i,k,j,t)
        pos[t]=v
    return pos,dict(changes=sum(int((pos[t]!=f.base[t]).sum()) for t in T))

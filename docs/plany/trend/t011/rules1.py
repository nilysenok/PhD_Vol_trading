"""Registered development rules 51–53. Values are fractions of one of three seats."""
from control import np,pd,T


def monthly(f,selector):
    seats=np.zeros_like(f.seat)
    changes=ties=0
    for i in np.flatnonzero(f.reset&f.row):
        chosen,tie=selector(i)
        ties+=int(tie)
        changes+=int(set(chosen)!=set(np.flatnonzero(f.seat[i])))
        seats[f.start==i]=np.isin(np.arange(17),chosen)
    pos={}
    for j,t in enumerate(T):
        b=f.m.bars['H1'][t]
        pos[t]=seats[b.cal[b.didx],j]*f.signal[t][0]
    return pos,dict(month_changes=changes,ties=ties)


def entry_weight(x,weight):
    entered=(x>0)&(np.r_[0,x[:-1]]==0)
    ix=np.maximum.accumulate(np.where(entered,np.arange(len(x)),0))
    return x*weight[ix]


def r51(f,case):
    if case=='A':
        def keep(i):
            idx=slice(f.start[i-1],i)
            counts=((f.rank[idx]<3)&np.isfinite(f.hh[idx])).sum(axis=0)
            order=np.lexsort((f.rank[i-1],-counts))
            ch=order[:3]
            return ch[f.passed[i-1,ch]],counts[order[2]]==counts[order[3]]
        return monthly(f,keep)
    if case=='B':
        pos={t:np.zeros_like(f.base[t]) for t in T}
        extensions=missed=blocked=0
        for i in np.flatnonzero(f.reset&f.row):
            prev=[j for j,t in enumerate(T) if f.last[i-1,j]>=0 and pos[t][f.last[i-1,j]]]
            held=[j for j in prev if f.passed[i-1,j] and f.on[i-1,j]]
            missed+=len(prev)-len(held)
            normal=[j for j in f.rank[i-1].argsort() if f.seat[i,j] and j not in held]
            chosen=held+normal[:3-len(held)]
            blocked+=len(held)+len(normal)-len(chosen)
            end=np.flatnonzero(f.start==i)[-1]
            for j in chosen:
                t=T[j]
                sl=slice(f.last[i-1,j]+1,f.last[end,j]+1)
                cur=f.signal[t][0][sl]
                if not f.seat[i,j]:
                    extensions+=1
                    cur=np.minimum.accumulate(cur)
                pos[t][sl]=cur
        return pos,dict(extensions=extensions,missed=missed,blocked=blocked)
    assert case=='C'
    pos={}
    for t,b in f.m.bars['H1'].items():
        weak=(b.h-np.maximum(b.o,b.c))>(b.h-b.l)/2
        pos[t]=entry_weight(f.base[t],np.where(weak,.5,1.))
    return pos,{}

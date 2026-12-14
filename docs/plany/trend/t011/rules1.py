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

def apply_days(f,wt):
    return {t:f.signal[t][0]*wt[b.cal[b.didx],j] for j,t in enumerate(T) for b in [f.m.bars['H1'][t]]}


def r52(f,case):
    w=f.seat.astype(float)
    changed=0
    for i in np.flatnonzero(f.row):
        s=f.start[i]
        j=np.array([k for k in f.rank[s-1].argsort() if f.seat[i,k]],int)
        if case=='A' and len(j)>=2 and (f.passed[i-1]&f.on[i-1]).sum()>=9:
            w[i,j[:2]]=1.25
            w[i,j[2:]]=.5
            changed+=1
        if case=='B' and len(j)==3 and f.on[i-1,j].sum()==2:
            w[i,j]=np.where(f.on[i-1,j],1.25,.5)
            changed+=1
        if case=='C' and len(j)==3 and not f.on[s-1,j[-1]]:
            pool=[k for k in f.rank[s-1].argsort() if k not in j and f.passed[s-1,k] and f.on[s-1,k]]
            if pool:
                w[i,[j[-1],pool[0]]]=.5
                changed+=1
    pos=apply_days(f,w)
    added=lost=0.
    for t,b in f.m.bars['H1'].items():
        from control import M,S
        d=M.bar_series(b,pos[t]*S)
        diff=(d['g_close']-d['cost']-(f.w.G-f.w.C)[b.cal,T.index(t)])*100/17
        hi=w[b.cal,T.index(t)]>f.seat[b.cal,T.index(t)]
        added+=diff[hi].sum()
        lost+=diff[~hi].sum()
    return pos,dict(days=changed,bigger_pp=added,rest_pp=lost)

def edges(x):
    return np.flatnonzero(np.diff(np.r_[0,x])>0),np.flatnonzero(np.diff(np.r_[0,x])<0)


def r53(f,case):
    pos={}
    counts=bad=0
    night=[]
    for j,t in enumerate(T):
        b=f.m.bars['H1'][t]
        day=b.cal[b.didx]
        x=f.base[t]
        v=x.copy()
        starts,ends=edges(x)
        hour=f.labels[t].astype('datetime64[h]').astype(int)%24
        z=np.flatnonzero(np.r_[np.diff(day)!=0,True])
        med=pd.Series(np.where((hour[z]==18)&(b.v[z]>0),b.v[z],np.nan)).shift().rolling(20).median().values
        if case=='A':
            for i in ends:
                if hour[i]!=18 or not f.seat[day[i],j]:continue
                q=med[b.didx[i]]
                if not np.isfinite(q) or not np.isfinite(b.v[i]):bad+=1
                elif b.v[i]>q:
                    v[i]=1.
                    counts+=1
                    if i+1<len(x):night.append((np.log(b.o[i+1]/b.c[i]),np.log(b.c[i+1]/b.o[i+1])))
        elif case=='B':
            for a,e in zip(starts,np.r_[ends,len(x)]):
                hits=np.flatnonzero((hour[a+1:e]==18)&(b.c[a+1:e]<b.l[a]))
                if hits.size:
                    v[a+1+hits[0]:e]=0
                    counts+=1
        else:
            assert case=='C'
            for a,e,u,l in zip(starts,ends,starts[1:],np.r_[ends,len(x)][1:]):
                result=np.log(b.c[e]/b.c[a])+np.log1p(b.div[a+1:e+1]/b.c[a+1:e+1]).sum()-.001
                if result>=0 or f.start[day[u]]!=f.start[day[e]]:continue
                level=b.c[a:e+1].max()
                go=np.flatnonzero((b.c[u:l]>level)|(f.start[day[u:l]]!=f.start[day[e]]))
                v[u:u+go[0] if go.size else l]=0
                counts+=1
        pos[t]=v
    return pos,dict(events=counts,invalid=bad,night=(np.array(night).sum(0)*100/3).tolist() if night else [],
                    worst_gap=min([a*100/3 for a,b in night],default=None))

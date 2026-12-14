from rules2 import *


def r57(f,case):
    w=f.seat.astype(float)
    n=0
    if case=='A':
        for i in np.flatnonzero(f.row):
            names=f.held[i-1]
            if names.sum()>=2 and np.all((f.w.G-f.w.C)[i-1,names]<0):
                w[i,names]*=.5
                n+=1
        return apply_days(f,w),dict(days=n)
    valid=f.fresh&np.roll(f.fresh,1,axis=0)&(abs(np.log1p(f.ret))<=np.log(2))
    if case=='B':
        idx=f.m.ref['idx']
        ret=pd.Series(idx[1],index=pd.DatetimeIndex(idx[0])).reindex(f.ds).pct_change(fill_method=None).values
        for i in np.flatnonzero(f.reset&f.row):
            names=[k for k in f.rank[i-1].argsort() if f.seat[i,k]]
            if len(names)<2:continue
            u=np.arange(i-63,i)
            v=u[valid[u][:,names].all(axis=1)&(ret[u]<0)]
            if len(v)<10:continue
            z=f.ret[v][:,names].mean(axis=0)
            if z.min()<ret[v].mean() and z.min()<z.max():
                w[f.start==i,names[z.argmin()]]=.5
                w[f.start==i,names[z.argmax()]]=1.5
                n+=1
        return apply_days(f,w),dict(months=n)
    assert case=='C'
    pos={}
    same=miss=0
    for j,t in enumerate(T):
        b=f.m.bars['H1'][t]
        day=b.cal[b.didx]
        v=f.base[t].copy()
        a,e=edges(v)
        for i,k in zip(a,np.r_[e,len(v)]):
            y=day[i]-1
            if (valid[y].all() and f.ret[y,j]<0 and np.median(np.delete(f.ret[y],j))>0):
                high=f.m.bars['D'][t].h[b.didx[i]-1]
                hit=np.flatnonzero(b.c[i:k]>high)
                if hit.size and hit[0]==0:same+=1
                if not hit.size:miss+=1
                v[i:i+hit[0] if hit.size else k]=0
                n+=1
        pos[t]=v
    return pos,dict(n=n,same=same,miss=miss)

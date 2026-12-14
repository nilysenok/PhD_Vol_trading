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

def r58(f,case):
    w=f.seat.astype(float)
    n=0
    for i in np.flatnonzero(f.reset&f.row):
        month=f.start==i
        sel=[k for k in f.rank[i-1].argsort() if f.seat[i,k]]
        if case=='B':
            if len(sel)<2 or i<64 or not f.fresh[i-64:i].all():continue
            r=np.diff(np.log(f.close[i-64:i]),axis=0)
            if np.max(abs(r))>np.log(2):continue
            z=np.array([(r[:,j]>np.median(np.delete(r,j,axis=1),axis=1)).mean() for j in sel])
            if z.max()>.5>z.min():
                w[month,sel[z.argmax()]]=1.5
                w[month,sel[z.argmin()]]=.5
                n+=1
            continue
        for j in sel:
            b=f.m.bars['D'][T[j]]
            k=np.searchsorted(b.cal,i)
            if k<64:continue
            r=np.diff(np.log(b.c[k-64:k]))
            if np.max(abs(r))>np.log(2):continue
            if case=='A':
                if r.sum()-max(0,r.max())<=f.rf[b.cal[k-1]]-f.rf[b.cal[k-64]]:
                    w[month,j]=.5
                    n+=1
            else:
                assert case=='C'
                if np.log(b.c[k-63:k]/b.o[k-63:k]).sum()<=0:
                    n+=1
                    for day in np.flatnonzero(month):
                        w[day,j]=0
                        if f.fresh[day,j]:
                            l=np.searchsorted(b.cal,day)
                            if b.c[l]>max(b.o[l],b.c[k-1]):break
    return apply_days(f,w),dict(events=n)

def r59(f,case):
    pos={}
    n=back=0
    for j,t in enumerate(T):
        b=f.m.bars['H1'][t]
        day=b.cal[b.didx]
        x=f.base[t]
        v=x.copy()
        starts,ends=edges(x)
        for z,(i,k) in enumerate(zip(starts,np.r_[ends,len(x)])):
            if case=='A':
                if i+50>=k or b.c[i+50]>b.c[i]:continue
                level=b.h[i+1:i+51].max()
                go=np.flatnonzero(b.c[i+51:k]>level)
                v[i+50:i+51+go[0] if go.size else k]=.5
                n+=1
                back+=int(go.size>0)
            elif case=='B':
                go=np.flatnonzero(b.c[i+1:k]>f.signal[t][1][i+1:k])
                v[i:i+1+go[0] if go.size else k]=.5
                n+=1
                back+=int(go.size>0)
            else:
                assert case=='C'
                d=day[i]
                if not z or f.start[d]!=f.start[day[ends[z-1]]]:continue
                other=f.seat[d].copy()
                other[j]=False
                if f.fresh[d-1,other].all() and f.on[d-1,other].any():
                    v[i:k]=.5
                    n+=1
        pos[t]=v
    return pos,dict(n=n,restored=back)

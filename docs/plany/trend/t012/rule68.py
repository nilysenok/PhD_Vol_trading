from common import *

def r68(f,case):
    pos={}
    n=0
    for j,t in enumerate(T):
        b=f.m.bars['H1'][t]
        day=b.cal[b.didx]
        x=f.base[t]
        v=x.copy()
        starts=np.flatnonzero(np.r_[True,np.diff(day)!=0])
        for i,k in zip(starts,np.r_[starts[1:],len(x)]):
            d=day[i]
            if not f.seat[d,j] or x[i] or f.on[d-1,j]:continue
            if not f.fresh[d-1].all() or f.on[d-1].sum()<9:continue
            c=b.c[i]
            if {'A':c>f.close[d-1,j],'B':b.o[i]<c<f.close[d-1,j],
                'C':c>(f.signal[t][1][i]+f.signal[t][2][i])/2}[case]:
                n+=1
                a=np.flatnonzero(x[i:k])
                v[i:i+a[0] if a.size else k]=.5
        pos[t]=v
    return pos,dict(days=n)

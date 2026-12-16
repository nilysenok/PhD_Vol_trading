from common import *

def r64(f,case):
    w=f.seat.astype(float)
    n=0
    for i in np.flatnonzero(f.row):
        j=np.array([k for k in f.rank[i-1].argsort() if f.seat[i,k] and f.held[i-1,k]],int)
        if len(j)<2 or not f.fresh[i-6:i,j].all():continue
        s=[]
        for k in j:
            b=f.m.bars['D'][T[k]]
            l=np.searchsorted(b.cal,i)
            intr=np.log(b.c[l-5:l]/b.o[l-5:l]).sum()
            gap=np.log(b.o[l-5:l]/b.c[l-6:l-1]).sum()
            s.append(dict(A=intr,B=gap,C=intr-gap)[case])
        if np.ptp(s)>0:
            w[i,j[np.argmax(s)]]=1.5
            w[i,j[np.argmin(s)]]=.5
            n+=1
    return apply_days(f,w),dict(days=n)

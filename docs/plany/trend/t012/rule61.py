from common import *

def r61(f,case):
    def edit(v,b,day,i,k,j,t):
        d=day[i]
        n=11 if case=='C' else 6
        if not f.fresh[d-n:d].all():return
        r=f.close[d-1]/f.close[d-6]-1
        m=np.median(np.delete(r,j))
        if case=='A':hit=0<r[j]<m
        elif case=='B':hit=r[j]<0<m
        else:
            q=f.close[d-6]/f.close[d-11]-1
            hit=r[j]<m and q[j]<np.median(np.delete(q,j))
        if hit:
            ix=np.flatnonzero(b.c[i+1:k]>b.h[i])
            v[i:i+1+ix[0] if ix.size else k]=.5
    return episodes(f,edit)

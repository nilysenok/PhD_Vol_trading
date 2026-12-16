from common import *

def r67(f,case):
    def edit(v,b,day,i,k,j,t):
        d=day[i]
        state,upper=f.signal[t][:2]
        if not (f.reset[d] and d!=day[i-1] and not f.seat[d-1,j] and state[i-50:i].all()):return
        c=b.c[i-50:i]
        flag={'A':not (c>upper[i-50:i]).any(),
              'B':max(b.h[i-50:i-25])>max(b.h[i-25:i]),
              'C':c[0]<c[-1]<c.mean()}[case]
        if flag:
            a=np.flatnonzero(b.c[i:k]>upper[i:k])
            v[i:i+a[0] if a.size else k]=.5
    return episodes(f,edit)

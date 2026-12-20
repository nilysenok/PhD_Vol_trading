import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win


def signals(t,hour,o,h,l,c,k,right):
    n = len(t)
    i = np.arange(n)
    age = i-np.maximum.accumulate(np.where(k,-1,i))-1
    def level(span):
        return win(h[:-1],span).max(1),win(l[:-1],span).min(1)
    high,low = level(6)
    w = high-low
    a = (age[12:]>=12)&(c[12:]>high[6:])
    high,low = level(5)
    b = (age[15:]>=15)&(c[15:]>high[10:])&(low[10:]>level(10)[1][:-5])
    flat = abs(c[14:-1]-o[10:-5])<=.25*(high[10:]-low[10:])+1e-10
    picks = dict(A=np.r_[np.zeros(12,bool),a&(w[6:]<w[:-6]/2-1e-10)],
                 A2=np.r_[np.zeros(12,bool),a],B=np.r_[np.zeros(15,bool),b&flat],
                 B2=np.r_[np.zeros(15,bool),b],C=np.zeros(n,bool),C2=np.zeros(n,bool))
    for segment in np.split(np.where(k)[0],np.where(np.diff(np.where(k)[0])!=1)[0]+1):
        dv = np.diff(c[segment])
        use = np.flatnonzero(dv)
        if len(use)<3:
            continue
        chunks = np.split(use,np.where(np.diff(np.sign(dv[use]))!=0)[0]+1)
        for pos in range(2,len(chunks)):
            up,dn,again = chunks[pos-2:pos+1]
            if dv[again[0]]<=0:
                continue
            at = segment[again[0]+1]
            picks['C2'][at] = True
            picks['C'][at] = len(dn)>=len(up) and -dv[dn].sum()<dv[up].sum()/2-1e-10
    return {s:(t,trigger,~k) for s,trigger in picks.items()}

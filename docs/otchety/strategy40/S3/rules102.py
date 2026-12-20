import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win


def signals(t,hour,o,h,l,c,k,right):
    gap = np.diff(t,prepend=t[0]-1)-1
    elapsed = np.diff(hour,prepend=hour[0]-1)
    i = np.arange(len(t))
    last = np.maximum.accumulate(np.where(elapsed>=96,i,-1))
    pop = np.r_[np.zeros(50,bool),c[50:]>win(h[:-1],50).max(1)]
    reset = pop&(i-last>=50)&k
    recent = np.maximum.accumulate(np.where(reset,i,-1))
    a = k&((last<0)|(recent>last))
    freeze = ((gap>0)|(elapsed>=72))&right&np.roll(right,1)&(c<=np.roll(c,1))
    day = t//9
    b = k&(np.maximum.accumulate(np.where(freeze,day,-1))<day)
    short = (gap>0)&(gap<=2)&(elapsed<72)
    live = k.copy()
    until = -1
    for start in np.flatnonzero(gap>0):
        if not short[start] and start>=until:
            continue
        until = start+17
        if not live[start-1]:
            live[start:start+17] = False
        else:
            off = np.where(~k[start:start+17])[0]
            if len(off):
                live[start+off[0]:start+17] = False
    return {key:(t,v,~v) for key,v in dict(A=a,B=b,C=live,A2=k,B2=k,C2=k).items()}

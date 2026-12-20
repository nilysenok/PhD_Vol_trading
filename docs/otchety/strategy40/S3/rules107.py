import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
from states import carry


def signals(t,hour,o,h,l,c,k,right):
    n = len(t)
    ix = np.arange(n)
    done = np.flatnonzero(np.bincount(t//9)==9)
    ends = done*9+8
    low = win(l,9).min(1)[np.searchsorted(t,ends)-8]
    support = win(low,20).min(1)
    high = np.r_[np.zeros(39,bool),support[20:]>support[:-20]]
    rising = np.r_[False,high][np.searchsorted(ends,t,side='right')]
    a = carry(n,ix,k&right,~right|(~k&~rising))
    diff = np.diff(low)
    strong = (diff[1:]>0)&(diff[:-1]>0)
    weak = (diff[1:]<0)&(diff[:-1]<0)
    blocked = carry(n,np.searchsorted(t,ends[2:]),weak,strong)
    up = np.r_[np.zeros(9,bool),c[9:]>win(h[:-1],9).max(1)]
    down = np.r_[np.zeros(9,bool),c[9:]<win(l[:-1],9).min(1)]
    total = np.cumsum(up.astype(int)-down)
    active = np.where(k&~np.r_[False,k[:-1]],ix,0)
    start = np.maximum.accumulate(active)
    bad = np.maximum.accumulate(np.where(k&(total<total[start]),ix,-1))
    return {'A':a,'B':k&~blocked,'C':k&(start>bad)}

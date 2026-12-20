import numpy as np


def signals(o,h,l,c,k,end):
    starts = np.flatnonzero(k&~np.r_[False,k[:-1]])
    stops = np.flatnonzero(~k&np.r_[False,k[:-1]])
    result = {key:(np.zeros_like(k),~k) for key in 'ABC'}
    for t,b in zip(starts,np.r_[stops,len(k)]):
        u = h[t-50:t].max()
        for i in range(t+2,b):
            if l[t]<l[i-1]<min(l[i-2],l[i]):
                result['A'][0][i] = True
                break
        for i in range(t+3,b):
            low = l[i-2:i+1].min()
            if low>u and h[i-2:i+1].max()-low<h[t]-l[t]:
                result['B'][0][i] = True
                break
        for i in range(t+2,min(b,t+10)):
            if c[i-1]<=u<c[i]:
                result['C'][0][i] = True
                break
    return result

"""Reconstruct completed runs and stop each extension at its first break."""
import numpy as np


def signals(t,hours,o,h,l,c,k,right):
    paths = {name:k.copy() for name in 'ABCH'}
    changes = np.diff(np.r_[0,k.astype(int),0])
    starts = np.where(changes==1)[0]
    for first,last,following in zip(starts,np.where(changes==-1)[0],np.r_[starts[1:],len(k)]):
        if not right[last-1] or last==len(k):
            continue
        prices = {'A':c[first],'H':-np.inf}
        span = np.arange(first,last)
        for day in np.unique(t[span]//9):
            group = span[t[span]//9==day]
            if len(group)==9 and np.all(l[group]>h[first]):
                prices['B'] = np.min(l[group])
                break
        top = span[1:-1]
        top = top[(h[top]>h[top+1])&(h[top]>h[top-1])]
        if len(top)>=2 and h[top[-1]]>h[top[-2]]:
            lo = first if len(top)==2 else top[-3]+1
            prices['C'] = l[lo:top[-2]+1].min()
        stop = min(following,last+18)
        for name,value in prices.items():
            safe = right[last:stop] & (c[last:stop]>value)
            paths[name][last:stop] = np.logical_and.accumulate(safe)
    return paths

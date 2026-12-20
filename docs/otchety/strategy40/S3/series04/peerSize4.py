import numpy as np


def portions(g,x,key,lag,small):
    held = x['held']
    weight = np.zeros_like(held,float)
    plus,minus = np.zeros_like(held),np.zeros_like(held)
    for j in range(held.shape[1]):
        start = np.flatnonzero(x['fills'][:,j]==1)
        end = np.r_[np.flatnonzero(x['fills'][:,j]==-1),len(weight)]
        for t,z in zip(start,end):
            weight[t:z,j] = .5 if small(t,j) else 1.
            for day in range(t//9+1,(z-1)//9+1):
                code = x['reasons'][day,j]
                if code not in (1,2):
                    continue
                add = code==2
                (plus if add else minus)[day*9,j] = True
                u = day*9+lag[0 if add else 1]-1
                if u<z and np.isfinite(g['o'][u,j]):
                    weight[u:z,j] = 1. if add else .5
    # An exit on the first opening prevails over a scheduled partial trade.
    for i,j in np.argwhere((x['reasons']==1)|(x['reasons']==2)):
        assert held[i*9-1,j]
        (plus if x['reasons'][i,j]==2 else minus)[9*i,j] = True
    return weight,plus,minus

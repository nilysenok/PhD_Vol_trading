import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    i=p.day
    keep=set(p.base)
    if i<255:
        return keep
    grid=d['c'][i-255:i].T
    observed=(grid>0)&np.isfinite(grid)&d['fresh'][i-255:i].T
    boundary=observed[:,:3].all(1)&observed[:,231:234].all(1)&observed[:,-3:].all(1)
    if boundary.sum()<9:
        return keep
    for j in p.base:
        if held[-1,j] or not all(observed[j]):
            continue
        prices=np.round(grid[j],12)
        others=grid[boundary&(np.arange(17)!=j)]
        signals=[]
        for dist in (252,21):
            x=np.round(grid[j,252:]/grid[j,252-dist:255-dist]-1,12)
            y=np.round(others[:,252:]/others[:,252-dist:255-dist]-1,12)
            center=np.median(y,axis=0).round(12)
            signals.append(x if key in 'DEF' else y.mean(0).round(12) if key in 'AG' else center)
        annual,month=signals
        if key in 'ADG':
            drop=not d['k'][i-2,j] and d['k'][i-1,j] and prices[-2]>=prices[-1]
            drop=drop and annual[1]>0 and annual[2]>0 and month[2]<0
            drop=drop and (month[1]<0 if key=='G' else month[1]>=0)
        elif key in 'BEI':
            drop=prices[254]>max(prices[233:254]) and prices[253]<=max(prices[232:253])
            drop=drop and annual[1]<0 and annual[2]<0
            if month[2]>0:
                if (key=='I' and month[1]>0) or (key!='I' and month[1]<=0):
                    drop=False
        else:
            opposite=[np.sign(u)*np.sign(v)==-1 for u,v in zip(annual,month)]
            drop=prices[-1]<=max(prices[:-1]) and x[2]>center[2]
            drop=drop and opposite==[key=='J',True,True]
        if drop:
            keep.remove(j)
            trace[j]=1
    return keep

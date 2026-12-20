import numpy as np
from math import fsum


def score(d):
    z = {k:np.full(17,np.nan) for k in 'JGHCBA'}
    for j in range(17):
        if not d['fresh'][-1,j]:
            continue
        first = None
        rows = []
        age = 0
        prev = False
        for q,t in enumerate(np.flatnonzero(d['fresh'][:,j])):
            on = d['k'][t,j]
            if first is not None:
                rows.append((first,age,int(on),np.log(d['c'][t,j]/price)+d['paid'][t,j]))
                age += 1
                if not on:
                    first = None
            if on and not prev and q and d['row'][t]:
                first,age = t,0
            prev,price = on,d['c'][t,j]
        length = min(age,5) if first is not None else 0
        for labels in ('HGJ','ABC'):
            data,won,counts,earned = [],{}, {}, {}
            for origin,h,success,step in rows:
                if origin==first and labels=='HGJ':
                    continue
                earned.setdefault(origin,[])
                data.append(step)
                counts[h] = counts.get(h,0)+1
                won[h] = won.get(h,0)+success
                if success and h<length:
                    earned[origin].append(step)
            if len(data)>=3:
                z[labels[0]][j] = (fsum(data)-len(earned)*.001)/len(data)
                z[labels[1]][j] = fsum(won[k]/counts[k] for k in counts)/len(counts)
            gains = sorted(fsum(w)-.001 for w in earned.values() if length and len(w)==length)
            if len(gains)>1:
                i,x = divmod(len(gains)-1,4)
                z[labels[2]][j] = gains[i]+x*.25*(gains[i+1]-gains[i])
    return z

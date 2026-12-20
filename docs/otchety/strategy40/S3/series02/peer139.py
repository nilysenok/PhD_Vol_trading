import numpy as np
from math import fsum


def score(d):
    out = {k:np.full(17,np.nan) for k in 'LEFJGHABC'}
    samples = []
    tag,years,now,rate = {},{}, {}, {}
    N,S = {},{}
    for name in range(17):
        px = d['c'][:,name]
        seen = np.where(d['fresh'][:,name])[0]
        N[name] = S[name] = 0
        for i,(before,day) in enumerate(zip(seen,seen[1:]),1):
            if d['row'][before] and d['right'][before,name] and d['k'][before,name]:
                N[name] += 1
                S[name] += int(d['k'][day,name])
            if d['row'][day] and d['k'][day,name] and not d['k'][before,name]:
                large = px[day]>=1.01*px[before]
                tag[name] = large
                if len(seen)-i>5:
                    dates = seen[i+1:i+6]
                    cash = fsum(d['paid'][dates,name])
                    samples.append((name,large,np.log(px[dates[-1]]/px[day])+cash-.001))
        if N[name]:
            rate[name] = S[name]/N[name]
        if not (d['fresh'][-1,name] and d['k'][-1,name]):
            continue
        if len(px)>=6 and d['fresh'][-6:,name].all():
            now[name] = np.log(px[-1]/px[-6])+fsum(d['paid'][-5:,name])-.001
            distinct = set()
            for day in reversed(range(len(px))):
                if not d['right'][day,name]:
                    break
                distinct.add(d['month'][day])
            years[name] = len(distinct)
    for j in np.where(d['fresh'][-1]&d['k'][-1])[0]:
        local,foreign = [],[]
        for name,kind,result in samples:
            if kind==tag.get(j):
                (local if j==name else foreign).append(result)
        for label,values in [('A',local if len(local)>4 else foreign),('H',local),('F',foreign)]:
            if values:
                out[label][j] = fsum(values)/len(values)
        out['G'][j] = rate.get(j,np.nan)
        others = [rate[name] for name in rate if name!=j]
        if others:
            out['E'][j] = fsum(others)/len(others)
            out['B'][j] = (20*out['E'][j]+S[j])/(20+N[j])
        if j in now:
            out['J'][j] = now[j]
            group = [v for k,v in now.items() if k!=j and years[k]==years[j]]
            if group:
                out['L'][j] = fsum(group)/len(group)
                out['C'][j] = now[j]-out['L'][j]
    return out

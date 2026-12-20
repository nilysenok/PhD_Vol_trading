"""Cross-check daily ranks and payment memory by ticker."""
import numpy as np

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,trace):
    last = p.day-1
    bought = {j for j in p.prev & p.base if j in s.get('seen',set()) or 1 in fills[-9:,j]}
    s['seen'] = bought
    eligible = {j:np.round(d['c'][last,j]/d['c'][last-1,j],12)
                for j in range(17) if d['fresh'][last,j] and d['fresh'][last-1,j]}
    if len(eligible)<9:
        return set(p.base)
    seq = sorted(eligible.values())
    mid = (seq[(len(seq)-1)//2]+seq[len(seq)//2])/2
    broad = seq[(len(seq)-1)//2]>1
    row = d['fx'][p.day]
    result = set(p.base)
    for j in p.base & set(eligible):
        value = eligible[j]
        up = row[0]==1 and row[1]==1
        if key in ('A','D','G'):
            if held[-1,j] or j in bought:
                continue
            price = broad and value<=mid
        elif key in ('B','E','I'):
            o = d['hour_o'][last,0,j]
            if held[-1,j] or not (np.isfinite(o) and o>0):
                continue
            price = mid<1<value and d['c'][last-1,j]<o and o>=d['c'][last,j]
        else:
            if not held[-1,j]:
                continue
            price = broad and value<mid
            up = row[3]==1 and row[4]==1 and row[1]==-1
        if (key in 'DEF' or up) and (key in 'GIJ' or price):
            trace[j] = 1
            result.remove(j)
    return result

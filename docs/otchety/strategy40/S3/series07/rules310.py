"""Morning vector decision with state limited to purchases inside the same H spell."""
import numpy as np

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    paid = (s.get('paid',np.zeros(17,bool)) | (fills[-9:]>0).any(0)) & p.prev & p.base
    s['paid'] = paid
    occupied = held[-1]
    pool = d['fresh'][i-2:i].all(0)
    if pool.sum()<9:
        return p.base.copy()
    move = np.zeros(17)
    move[pool] = np.round(d['c'][i-1,pool]/d['c'][i-2,pool],12)
    med = np.median(move[pool])
    majority = 2*np.count_nonzero(move>1)>pool.sum()
    update,sign,_,third,earlier = d['fx'][i]
    fx = bool(update) and sign>0
    if key in 'ADG':
        possible = ~occupied & ~paid
        local = majority & (move<=med)
    elif key in 'BEI':
        first = d['hour_o'][i-1,0]
        possible = ~occupied & np.isfinite(first) & (first>0)
        local = (med<1)&(move>1)&(first>d['c'][i-2])&(d['c'][i-1]<=first)
    else:
        possible = occupied
        local = majority & (move<med)
        fx = bool(third) and earlier>0 and sign<0
    cause = local if key in 'DEF' else fx if key in 'GIJ' else local&fx
    stop = pool & p.base & possible & cause
    trace[stop] = 1
    return p.base & ~stop

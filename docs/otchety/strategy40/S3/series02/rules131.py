"""Complete session evidence and a single expiry at the next observed 18."""
import numpy as np


def plan(g):
    k,o,c = g['k']&g['right'],g['o'],g['c']
    out = {key:np.zeros_like(k) for key in 'ABCHGJ'}
    full = np.isfinite(c).reshape(-1,9,17).all(1)
    score = np.zeros((2,17))
    live = np.zeros((2,17),bool)
    allow = np.zeros((4,17),bool)
    allow[:2] = True
    for i,base in enumerate(k):
        d = i//9
        if i%9==8:
            at = np.isfinite(c[i])
            live[:,at] = False
            ok = full[d] & k[i-8:i+1].all(0)
            for a,x in enumerate((c[i-8],o[i-8])):
                score[a,ok] += np.log(c[i,ok]/x[ok])
            pair = full[d]&full[d-1]&(d>0)
            for a,t in enumerate((i,i-8)):
                allow[a,at] = (~pair | (c[t]>c[t-9]))[at]
            strong = full[d]&(c[i-8]>=1.003*o[i-8])
            allow[3,at] = strong[at]
            allow[2,at] = (strong&(c[i-8]<c[i-4])&(c[i-4]<c[i]))[at]
        elif i:
            loss = k[i-1]&~base
            live[:,loss] = np.round(score[:,loss],12)>0
        score[:,~base] = 0
        live[:,base|~g['right'][i]] = False
        out['A'][i],out['H'][i] = base | live
        for a,name in enumerate('BGCJ'):
            out[name][i] = allow[a]&base
    return out

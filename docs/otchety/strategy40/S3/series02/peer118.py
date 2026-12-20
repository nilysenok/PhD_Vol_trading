"""Segment each right spell and resolve the first return to a prior episode high."""
import numpy as np


def plan(g):
    out = {k:np.zeros_like(g['k']) for k in 'ABCH'}
    for j,rights in enumerate(g['right'].T):
        edge = np.diff(np.r_[0,rights,0])
        for begin,finish in zip(np.flatnonzero(edge>0),np.flatnonzero(edge<0)):
            t = begin+np.flatnonzero(np.isfinite(g['o'][begin:finish,j]))
            p = g['c'][t,j]
            valid = g['aligned'][t//9] & np.isfinite(g['lag_index'][t//9])
            ratio = p/g['lag_index'][t//9]
            toggles = np.diff(np.r_[0,g['k'][t,j],0])
            on,off = (np.flatnonzero(toggles==v) for v in (1,-1))
            for ix,(b,e) in enumerate(zip(on,off)):
                limit = finish if e==len(t) else t[e]
                if not ix:
                    for mask in out.values():
                        mask[t[b]:limit,j] = True
                    continue
                prev = p[on[ix-1]:off[ix-1]]
                top = off[ix-1]-1-prev[::-1].argmax()
                trough = top+p[top:b+1].argmin()
                depth = np.log(p[top]/p[trough])
                if ix==1 or 0<depth<before:
                    out['A'][t[b]:limit,j] = True
                before = depth
                hits = np.where(p[trough:e]>=p[top])[0]+trough
                entr = hits[hits>=b]
                if not len(entr):
                    continue
                start = t[entr[0]]
                out['H'][start:limit,j] = True
                if depth==0:
                    continue
                if hits[0]<2*trough-top:
                    out['B'][start:limit,j] = True
                earlier = ratio[trough:hits[0]]>=ratio[top]
                if valid[top:entr[0]+1].all() and earlier.any():
                    out['C'][start:limit,j] = True
    return out

"""Independent event view. Store last buy and state of each interrupted name."""
import numpy as np


def act(d,p,key,s,old,held,fills,why,trigger,ready):
    day = p.day
    if p.init:
        return p.base.copy()
    t = day*9
    kind = next(tag for tag,group in zip('ABC',('ADG','BEI','CFJ')) if key in group)
    windows = s.setdefault('blocks',{})
    out = set()
    for j in sorted(set(windows)|p.base):
        if j in windows:
            stop,at,mark = windows[j]
            if j not in p.base or False in d['hour_k'][day-1,:,j]:
                del windows[j]
                if stop!=-1:
                    why[j] = 4
            elif stop==-1:
                out.add(j)
                continue
            else:
                if at is None and not held[-1,j]:
                    at = next(v for v in range(t-1,stop-1,-1) if fills[v,j]==-1)
                    windows[j] = stop,at,mark
                    why[j] = 2
                if at is not None and key not in 'GIJ':
                    if key not in 'ABC' or ready(d,p,kind,j,at,mark):
                        windows[j] = -1,None,None
                        why[j] = 3
                        out.add(j)
                continue
        if j not in p.base:
            continue
        out.add(j)
        if j not in old or not held[-1,j]:
            continue
        at = np.nonzero(fills[:,j]==1)[0][-1]
        hours = d['hour_k'][at//9:day,:,j].ravel()
        if False in hours[at%9:]:
            continue
        value = trigger(d,p,kind,j,at,held,fills)
        if value is not None:
            windows[j] = t,None,value
            why[j] = 1
            out.remove(j)
    if p.meeting or old!=out:
        return out

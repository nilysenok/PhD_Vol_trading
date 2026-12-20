from night3 import bars
import numpy as np


LIVE = 'BE'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        s['wait'] = {}
        return p.base
    if not p.meeting:
        if not s['wait']:
            return None
        change = old.copy()
        for j,rec in list(s['wait'].items()):
            if key in LIVE:
                value = bars(d,i,rec[0])[1][:,j]
                if np.round(value.sum()+rec[1],12)>=0:
                    trace[j] = 3
                    change[j] = True
                    del s['wait'][j]
            else:
                a,threshold = rec
                now = bars(d,i,i-1)[1][0,[a,j]].round(12)
                if not np.isfinite(now).all():
                    continue
                good = now>threshold
                if good.any():
                    del s['wait'][j]
                    if good[1] and (not good[0] or now[1]>now[0]):
                        change[j],change[a],trace[j] = True,False,3
                    else:
                        trace[j] = 4
        return change if (change!=old).any() else None
    s['wait'] = {}
    goal = p.base.copy()
    g,u = bars(d,i,i-5)
    if key in LIVE:
        for j in np.flatnonzero(goal&~p.prev&~held[-1]):
            if not (fills[:,j]<0).any():
                continue
            if not np.isfinite(g[:,j]).all():
                trace[j] = 5
                continue
            z = np.flatnonzero(g[:,j].round(12)<0)
            if not len(z):
                continue
            start = z[-1] if key=='B' else 0
            values = np.cumsum(u[start:,j])+g[z[-1],j]
            ok = (values.round(12)>=0).any() if key=='B' else np.round(values[-1],12)>=0
            trace[j] = 1 if ok else 2
            if not ok:
                goal[j] = False
                s['wait'][j] = i-5+start,g[z[-1],j]
        return goal
    for a,j in zip(np.flatnonzero(old&~goal),np.flatnonzero(goal&~old)):
        left,right = g[:,a].round(12),g[:,j].round(12)
        if key in 'AD':
            days = np.flatnonzero(left>0)
            if not np.isfinite(left+right).all():
                trace[j] = 5
            elif len(days):
                later = right[days[-1]+1:]>0
                good = (later[:-1]&later[1:]).any() if key=='A' else np.round(g[:,j].sum(),12)>0
                trace[j] = 1 if good else 2
                if not good:
                    goal[a],goal[j] = True,False
            break
        if not np.isfinite(left[-2:]+right[-2:]).all():
            trace[j] = 5
            continue
        if (left[-2:]*right[-2:]<0).all() and left[-2]*left[-1]<0:
            days = u[-2:,[a,j]]
            accept = key=='F' and np.round(days[:,1].sum(),12)>np.round(days[:,0].sum(),12)
            if not accept:
                goal[a],goal[j] = True,False
            trace[j] = 1 if accept else 2
            if key=='C':
                s['wait'][j] = a,days.max(0).round(12)
    return goal

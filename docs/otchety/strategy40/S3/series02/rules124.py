"""One session at a time. No same-day use of a peer's state."""
import numpy as np
import author70


def plan(g):
    k,r,c = g['k'],g['right'],g['c']
    out = {key:np.zeros_like(k) for key in 'ABCHF'}
    held = author70.execute(g['o'],k,r,g['month'],1,1,False)['held']
    starts = np.full(17,-1)
    leaders = {}
    waiting = {}
    blocked = {}
    delayed = {}
    extending = np.zeros(17,bool)
    support = np.zeros(17)
    for d in range(len(k)//9):
        first = 9*d
        saved = starts.copy()
        for j in range(17):
            if not r[first,j]:
                blocked.pop(j,None)
                waiting.pop(j,None)
                delayed.pop(j,None)
                leaders.pop(j,None)
                starts[j] = -1
                extending[j] = False
                continue
            for t in range(first,first+9):
                if not np.isfinite(c[t,j]):
                    if t:
                        for path in out.values():
                            path[t,j] = path[t-1,j]
                    continue
                if k[t,j]:
                    if starts[j]<0:
                        starts[j] = t
                        support[j] = c[t,j]
                    extending[j] = False
                    out['C'][t,j] = True
                    if starts[j]<first:
                        out['F'][t,j] = True
                        out['H'][t,j] = delayed.get(j,-1)<d
                        out['A'][t,j] = j not in waiting
                        out['B'][t,j] = j not in blocked
                else:
                    if starts[j]>=0 and j in leaders:
                        extending[j] = any(saved[x]!=origin for x,origin in leaders[j].items())
                    extending[j] &= c[t,j]>=support[j]
                    out['C'][t,j] = extending[j]
                    starts[j] = -1
                    waiting.pop(j,None)
                    delayed.pop(j,None)
                    leaders.pop(j,None)
        for j,(other,u) in list(waiting.items()):
            if starts[other]!=u:
                waiting[j] = (other,-2)
            elif (held[first:first+9,[j,other]].all() and np.isfinite(c[first:first+9,[j,other]]).all()
                  and c[first+8,j]>=support[j] and c[first+8,other]>=support[other]):
                del waiting[j]
        members = sorted(np.flatnonzero(starts>=first),key=lambda j:starts[j])
        if len(members)==1:
            j = members[0]
            if j in blocked and all(saved[x]!=u for x,u in blocked[j].items()):
                del blocked[j]
        if len(members)>=2:
            a,b = members[:2]
            delayed[b] = d+1
            waiting[b] = a,starts[a]
            blocked[members[-1]] = {j:starts[j] for j in members[:-1]}
            known = [j for j in members if np.isfinite(c[first+8,j])]
            if known:
                winner = max(known,key=lambda j:c[first+8,j]/support[j])
                leaders[winner] = {j:starts[j] for j in members if j!=winner}
    return out

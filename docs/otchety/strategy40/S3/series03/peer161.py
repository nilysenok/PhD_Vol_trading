import numpy as np
from daily3 import view,pick
from roles3 import add
from peer70 import PositionQueue


def run(d,g,marks,key,delays):
    o,k = g['o'],g['k']
    right = np.zeros_like(k)
    labels = np.zeros_like(d['fresh'])
    q = PositionQueue(o,k,right,None,*delays,False)
    old = set()
    birth = {}
    races = []
    waiting = set()
    for t in range(len(o)):
        i = t//9
        if t%9==0:
            if marks[i]:
                p = view(d,i)
                base = pick(p)
                keep = set()
                if key in 'AE':
                    live = {j for j in old if q.position[j] and q.sell_at[j]<0}
                    keep = live if key=='E' else {j for j in live if any(q.fills[races[-1]:t,j]>0)}
                if key=='D':
                    keep = {j for j in old if birth[j]==len(races)-1}
                if key=='C':
                    keep = old-waiting
                    if p.active&(base-old):
                        waiting.update(old)
                if key=='B':
                    pool = [j for j in old-base if len(races)==birth[j]+2 and not
                            np.any(k[races[birth[j]]:t,j]&np.isfinite(o[races[birth[j]]:t,j]))]
                    order = lambda j:p.first.index(j) if j in p.first else len(p.first)+j
                    names = base.copy()
                    for a,b in zip(sorted(pool,key=order),sorted(base-old,key=order)):
                        if a in p.y and b in p.y and p.y[b]<=p.y[a]:
                            keep.add(a)
                            names = names-{b}|{a}
                else:
                    names = add(p,keep)
                labels[i,list(keep)] = True
                birth = {j:birth.get(j,len(races)) for j in names}
                waiting.intersection_update(names)
                races.append(t)
                old = names
            right[t:t+9,list(old)] = True
            if key in 'AE' and t and not np.array_equal(right[t],right[t-1]):
                q.rollover(t)
        if key in 'AE':
            q.fill_opening(t)
            if t%9:
                q.observe_close(t-1,False)
            if t%9==8:
                q.observe_close(t,True)
    result = dict(team=right[::9],protection=labels)
    if key in 'AE':
        result.update(orders=q.orders,held=q.held.astype(bool),fills=q.fills)
    return result

from daily3 import view,pick,empty,assign
import numpy as np


def schedule(d):
    r,m = empty(d,'ABCDEH')
    history = {k:[] for k in 'ABDH'}
    pending = set()
    for i in np.where(d['row'])[0]:
        p = view(d,i)
        domains = dict(A=set(p.price)-set(np.where(r['A'][i-1])[0]),
                       D=set(np.where(r['D'][i-1])[0]),
                       B=set(p.price)-p.active,H=set(p.price))
        initial = not d['row'][i-1]
        actions = set(r) if initial else set()
        for k,u in domains.items():
            x = next((v for v in p.price if v in u),None)
            y = next((v for v in p.pace if v in u),None)
            if x is None or x!=y:
                continue
            if history[k][-1:]!=[x]:
                actions.update('HE' if k=='H' else k)
            history[k].append(x)
        for j in pending & p.active & p.passed:
            if d['fresh'][i-1,j] and d['fresh'][i-2,j] and not (
                      d['k'][i-2,j] or d['passed'][i-2,j]):
                actions.add('C')
                pending.discard(j)
        if p.lead is not None:
            pending = {p.lead}-(p.active|p.passed)
        for key in r:
            spots = pick(p,p.active) if not initial and key in 'BE' else pick(p)
            assign(i,r,m,key,spots,key in actions)
    return r,m

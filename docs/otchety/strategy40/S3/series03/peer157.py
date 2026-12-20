from daily3 import view,pick,empty,assign
import numpy as np


def schedule(d):
    r,m = empty(d,'HABCDEF')
    held = {k:set() for k in r}
    history = []
    waiting = []
    benchmark = {}
    test = set()
    for i in np.where(d['row'])[0]:
        p = view(d,i)
        names = pick(p)
        prior = set(np.flatnonzero(d['k'][i-2]))
        exits = prior-p.active
        rising = [j for j in p.active-prior if all(d['fresh'][i-2:i,j])]
        changes = {}
        if not d['row'][i-1]:
            changes = dict.fromkeys(r,names)
        else:
            if p.lead is not None and history[-1:]!=[p.lead]:
                changes['H'] = names
            for key,owners in held.items():
                if key=='H':
                    continue
                if key=='C' and test:
                    if not names or exits&test:
                        changes['C'] = set()
                        test = set()
                    elif p.lead is not None and p.lead not in test:
                        changes['C'] = names
                        test = set()
                elif owners:
                    if exits&owners or (key in 'ABCE' and not names):
                        changes[key] = names
                elif key in 'EF':
                    changes[key] = names
                elif key=='A' and p.first and waiting:
                    width = len(set(p.first)&p.passed)
                    if 2*width>len(p.first) and min(waiting)<width/len(p.first):
                        changes[key] = names
                elif key=='B' and len(rising)>1:
                    changes[key] = names
                elif key=='C' and benchmark:
                    for j in p.first:
                        if j in names and j not in benchmark and p.x[j]>=next(iter(benchmark.values())):
                            test = {j}
                            changes['C'] = test
                            break
        for k in r:
            old = held[k]
            held[k] = changes.get(k,old)
            assign(i,r,m,k,held[k],k in changes)
            if k=='A':
                if held[k]:
                    waiting = []
                elif p.first:
                    waiting.append(len(p.passed&set(p.first))/len(p.first))
            if k=='C':
                if held[k]:
                    benchmark = {}
                elif not benchmark and p.first:
                    j = next((v for v in p.first if v in old),p.first[0])
                    benchmark = {j:p.x[j]}
        if p.lead is not None:
            history.append(p.lead)
    return r,m

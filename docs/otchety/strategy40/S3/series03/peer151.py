import numpy as np
from daily3 import view,pick,empty,assign


def schedule(d):
    books,marks = empty(d,'HABCD')
    meetings = []
    for i in np.where(d['row'])[0]:
        p = view(d,i)
        j = p.lead
        action = {}
        if not d['row'][i-1]:
            action = dict.fromkeys(books,pick(p))
        elif j is not None and meetings[-1:]!=[j]:
            action['H'] = pick(p)
            others = [a for a in p.first if a!=j]
            action['A'] = set(others[:3])&p.passed
            action['D'] = set(p.first[:2]+p.first[3:4])&p.passed
            old = set(np.flatnonzero(books['B'][i-1]))-{j}
            rank = {name:(v,name) for v,name in enumerate(p.first)}
            kept = sorted(old,key=lambda z:rank.get(z,(len(p.first),z)))
            action['B'] = set(kept[:2])|({j}&p.passed)
            if books['C'][i-1,j]:
                action['C'] = {j}|(set(others[:2])&p.passed)
        for k in books:
            assign(i,books,marks,k,action.get(k),k in action)
        if j is not None:
            meetings.append(j)
    return books,marks

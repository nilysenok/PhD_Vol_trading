import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    base = s.setdefault('base',{})
    base[i-1] = p.prev
    memory = s.setdefault('memory',{})
    for bar,j in zip(*np.where(fills[-9:]!=0)):
        end = 9*(i-1)+bar
        if fills[end,j]>0:
            memory.pop(j,None)
            continue
        start = int(np.flatnonzero(fills[:end,j]>0)[-1])
        removed = next((9*u for u in range(start//9+1,i) if j not in base[u]),end)
        k = d['hour_k'][:i,:,j].ravel()
        stopped = not k[start:removed].all()
        continuous = not stopped and k[removed:].all()
        def quote(t):
            return np.round(d['hour_o'][t//9,t%9,j],12)
        memory[j] = [2 if stopped else 1,quote(start),quote(end),continuous,None]
    team = p.base.copy()
    for j,rec in memory.items():
        rec[3] = bool(rec[3] and d['hour_k'][i-1,:,j].all())
        if j not in p.base:
            if rec[4] is True:
                rec[4] = False
            continue
        if rec[4] is None:
            rec[4] = True
        why[j] = rec[0]
        c = np.round(d['c'][i-1,j],12)
        if key=='D' or (key=='A' and rec[0]==1):
            permit = d['fresh'][i-1,j] and c>rec[2]
        elif key=='E' or (key=='B' and rec[0]==2):
            permit = d['fresh'][i-1,j] and c>=rec[1]
        elif key=='F' or (key=='C' and rec[0]==1 and rec[3]):
            permit = not rec[4]
        else:
            permit = True
        if not permit:
            team.remove(j)
            why[j] += 2
    if p.meeting or team!=old:
        return team

import math
import numpy as np
from daily3 import pick

LIVE = 'B'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    src = {}
    for j in range(17):
        op = np.round(d['hour_o'][i-1,0,j],12)
        if np.isfinite(op) and all(d['fresh'][i-2:i,j]):
            a,b = d['c'][i-2:i,j].round(12)
            src[j] = {z for z,yes in enumerate((op>a,b>op)) if yes}
    one = {j for j in src if len(src[j])==1}
    if key=='E':
        if p.meeting:
            return p.base
    elif key in ('A','D'):
        if p.meeting:
            s.clear()
            for j in (p.base-old)&p.active&one:
                s[j] = src[j]
                why[j] = 1
            return p.base-set(s)
        new = old.copy()
        for j in list(s):
            if False in d['hour_k'][i-1,:,j]:
                s.pop(j)
            elif j in one and ((src[j]==s[j])==(key=='D')):
                new.add(j)
                s.pop(j)
                why[j] = 2
        if new!=old:
            return new
    elif key=='B':
        for j in list(s):
            target,reason,cost = s[j]
            if target in src and not src[target]&reason:
                s.pop(j)
                continue
            if 'lost' not in cost:
                for u in range(9):
                    if fills[u-9,j]<0:
                        price = d['hour_o'][i-1,u,j]
                        cost['lost'] = round(math.log(price/cost['buy'])-.001,10)<0
                        break
        if p.meeting:
            proposal = p.base.copy()
            for j in (p.base-old)&set(s):
                if s[j][2].get('lost'):
                    why[j] = 3
                    proposal.remove(j)
                else:
                    s.pop(j)
            for j,y in zip(sorted((old-proposal)&actual),sorted(proposal-old)):
                if y in one:
                    b = next(u for u in range(len(fills)-1,-1,-1) if fills[u,j]>0)
                    s[j] = y,src[y],dict(buy=d['hour_o'][b//9,b%9,j])
                    why[j] = 4
            return proposal
    elif p.meeting:
        s.clear()
        if len(p.base)!=3:
            return p.base
        owners = set([j for j in p.first if j in p.base][:2])
        for j in (set(p.first)&p.passed&p.active&one)-owners:
            s[j] = [src[j],0]
        return owners
    else:
        for j,record in s.items():
            if j not in p.active and d['fresh'][i-1,j]:
                record[1] = max(record[1],1)
            if record[1]==1 and j in p.active&one and (key=='F' or src[j]!=record[0]):
                record[1] = 2
        ready = {j for j in s if s[j][1]==2}
        if len(ready)>1:
            for j in p.first:
                if j in ready&p.passed&p.active:
                    s.clear()
                    why[j] = 5
                    return old|{j}

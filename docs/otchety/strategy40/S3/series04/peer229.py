import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    on = set(np.flatnonzero(d['hour_k'][i-1,8]))
    rise,drop = set(),set()
    for j in range(17):
        path = [bool(d['hour_k'][i-2,8,j]),*d['hour_k'][i-1,:,j]]
        if j in on and not all(path):
            rise.add(j)
        if any(u and not v for u,v in zip(path,path[1:])):
            drop.add(j)
    sold = {j for j in range(17) if -1 in fills[-9:,j]}
    alive = actual&old&on
    sequence = p.first+sorted(p.base-set(p.first))
    buys = {j for j in range(17) if 1 in fills[-9:,j]}
    def decide(group):
        if p.meeting or group!=old:
            return group
    def cost(j):
        t = next(u for u in range(len(fills)-1,-1,-1) if fills[u,j]==1)
        return np.round(d['hour_o'][t//9,t%9,j],12)
    def higher(j,level):
        return d['fresh'][i-1,j] and np.round(d['c'][i-1,j],12)>level
    if key in 'CFJ':
        if not s:
            choices = []
            last = d['hour_k'].reshape(-1,17)
            for t in range(9*(i-1),9*i):
                for j in sorted(old):
                    if fills[t,j]<0 and not last[t-1,j]:
                        choices.append(j)
            if choices:
                s['old'] = choices[0]
                why[choices[0]] = 4
        elif 'purchased' in s or buys:
            if 'purchased' not in s:
                rank = p.first+sorted(buys-set(p.first))
                buyer = next(j for j in rank if j in buys)
                s['purchased'] = buyer,cost(buyer)
            now,basis = s['purchased']
            if key!='F' and now in actual and not higher(now,basis):
                why[now] = 2
                return decide(p.base&actual)
            why[now] = 5
            s.clear()
        if not s:
            return decide(p.base)
        fill = actual&p.base
        for j in sequence:
            if j in p.base-fill and (key=='J' or (p.base&rise=={j} and j!=s['old'])):
                fill.add(j)
                why[j] = 3
                break
        return decide(fill)
    a = key in 'ADG'
    if 'contract' not in s:
        possible = (alive&p.prev)-p.base
        if not possible or not (a or (len(actual)==3 and p.base-p.prev)):
            return decide(p.base)
        who = min(possible)
        s.update(contract=who,start=i,field=[],sold=False)
        why[who] = 1
    who = s['contract']
    if s['sold']:
        if a and buys:
            why[list(buys)] = 5
            s.clear()
            return decide(p.base)
    elif who in sold:
        if key in 'DE':
            s.clear()
            return decide(p.base)
        s['sold'] = True
    elif who in p.base:
        s.clear()
        return decide(p.base)
    if not a:
        seq = []
        for z in s['field']:
            if z in p.base&on and z not in actual|buys|drop:
                seq.append(z)
        for h1 in range(9):
            for y in sorted((p.base&rise)-old-actual-buys):
                if d['hour_k'][i-1,h1,y] and y not in seq:
                    prior = d['hour_k'][i-1,h1-1,y] if h1 else d['hour_k'][i-2,8,y]
                    if not prior:
                        seq.append(y)
                        why[y] = 6
        s['field'] = seq
    if s['sold']:
        if a:
            out = p.base&(rise|actual)
            why[list(out-actual)] = 3
            if who not in out:
                why[who] = 4
            return decide(out)
        grant = p.base-set(seq)
        if seq:
            why[seq] = 4
            past = [np.round(d['c'][t,who],12) for t in range(s['start']-1,i-1)
                    if d['fresh'][t,who]]
            if not higher(who,max(past,default=-math.inf)):
                return decide(grant)
            grant.add(seq[0])
            why[seq[0]] = 5
        s.clear()
        return decide(grant)
    keep = who in alive and key not in 'GI'
    if a and keep:
        paid = cost(who)
        keep = higher(who,paid) or (s['start']<i and d['fresh'][i-1,who] and
            np.round(d['c'][i-1,who],12)==paid)
    if not keep:
        return decide(p.base)
    why[who] = 2
    rights = {who}|(p.base&alive)
    for j in sequence:
        if j in p.base and len(rights)<3:
            rights.add(j)
    return decide(rights)

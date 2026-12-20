import math
import numpy as np
from daily3 import pick
from daily3 import view

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    new = pick(p)
    if key in ('I','B','E'):
        base = s.setdefault('m',set(old))
        if d['month'][i-1]!=d['month'][i]:
            carry = new.copy()
            j = s.get('added')
            if j is not None:
                if j in new&actual:
                    why[j] = 5
                else:
                    why[j] = 6
                    if key!='E':
                        carry.discard(j)
            s.clear()
            s['m'] = new
            return carry
        if s.get('used'):
            if 'added' in s:
                j = s['added']
                for f in fills[-9:,j]:
                    if f==1:
                        s['paid'] = True
                    if f==-1 and s.get('paid'):
                        del s['added']
                        why[j] = 4
                        return old-{j}
            return
        if len(base)==3:
            return
        names = [j for j in p.first if j in (p.passed&p.active)-base]
        choices = []
        for rank,j in enumerate(names):
            if key=='I':
                choices.append((rank,j))
            else:
                last = d['hour_k'][i-2,8,j]
                hour = None
                for z,k in enumerate(d['hour_k'][i-1,:,j]):
                    if k and not last:
                        hour = z
                    last = k
                if hour is not None:
                    choices.append((hour,j))
        if choices:
            j = min(choices)[1]
            s.update(used=True,added=j)
            why[j] = 1
            return old|{j}
        return
    prior = view(d,i-1)
    if key in ('C','J','F'):
        keep = set(old)
        for j in old.intersection(p.first):
            if (j not in new if key=='F' else j not in p.first[:3] and j not in p.passed):
                keep.remove(j)
                why[j] = 2
        if len(keep)<3:
            for j in p.first:
                if j in new-keep and (key=='J' or j in prior.first and j not in pick(prior)):
                    keep.add(j)
                    why[j] = 1
                    break
        if keep!=old:
            return keep
        return
    def crosses(j,k):
        return ({j,k}.issubset(p.first) and p.x[j]>p.x[k] and {j,k}.issubset(prior.first)
                and prior.x[j]<prior.x[k])
    if s:
        x,y = s['owner'],s['drop']
        for f in fills[-9:,x]:
            if f==1:
                s['paid'] = True
            elif f==-1 and s.get('paid'):
                why[x] = 4
                s.clear()
                return
        if y in p.active&p.passed and crosses(y,x):
            why[x],why[y] = 2,3
            s.clear()
            return old-{x}|{y}
        return
    names = [v for v in p.first if v in new-old]
    if len(old)<3:
        if names:
            extra = names[:3-len(old)]
            why[extra] = 1
            return old|set(extra)
        return
    for j in names:
        for k in reversed(p.first):
            if k not in old-new:
                continue
            if crosses(j,k) or (key=='G' and p.x[j]>p.x[k]):
                if key!='D':
                    s.update(owner=j,drop=k)
                why[j],why[k] = 1,2
                return old-{k}|{j}

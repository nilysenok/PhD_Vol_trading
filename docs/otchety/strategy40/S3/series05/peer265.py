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
    if key=='D':
        return p.base if p.meeting else None
    c = d['c']
    if 'early' in s:
        q = s['early']
        for v in fills[-9:,q]:
            if v==1 and 'bought' not in s and 'missed' not in s:
                s['bought'] = i-1
            if v==-1 and 'bought' in s:
                s['sold'] = True
    if p.meeting:
        past = s.copy()
        s.clear()
        j = past.get('early')
        if j in p.base:
            refuse = False
            if key in ('A','G','J','C') and 'bought' in past:
                refuse = past.get('sold',False) or key!='C'
                if key=='A':
                    values = [c[t,j] for t in range(past['bought'],i) if d['fresh'][t,j]]
                    s['peak'] = max(values,default=None)
            if key in ('I','B') and 'missed' in past:
                good = j in p.first and (c[i-1,j]>past['missed'] or
                                         key=='I' and c[i-1,j]==past['missed'])
                refuse = not good
            if refuse:
                why[j] = 3
                s['exclude'] = j
                return p.base-{j}
            why[j] = 5
        return p.base
    if 'peak' in s and 'exclude' in s:
        q = s['exclude']
        if d['fresh'][i-1,q]:
            if s['peak'] is not None and c[i-1,q]>s['peak']:
                del s['exclude']
                why[q] = 4
            elif s['peak'] is None:
                s['peak'] = c[i-1,q]
    v = p.base-{s.get('exclude')}
    current = pick(p)
    if 'early' not in s:
        before = view(d,i-1)
        pool = ((current&p.active)-p.base-actual)-set(before.first[:3])
        if pool:
            q = min(pool,key=p.first.index)
            s['early'] = q
            why[q] = 1
    if 'early' in s and 'missed' not in s:
        j = s['early']
        if j not in current and j in p.first and key!='F':
            s['missed'] = c[i-1,j]
            why[j] = 2
        else:
            if len(v)==3 and 'remove' not in s:
                ordered = p.first+sorted(v-set(p.first))
                s['remove'] = max(v-current or v,key=ordered.index)
            v.discard(s.get('remove'))
            v.add(j)
    if v!=old:
        return v

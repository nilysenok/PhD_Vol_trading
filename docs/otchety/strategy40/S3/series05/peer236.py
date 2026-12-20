import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if not s:
        s.update(rows={v:{j:i-1 for j in old} for v in range(3)},confirmed=set())
    reset = d['month'][i-1]!=d['month'][i]
    if not reset and not p.meeting:
        return
    rows = s['rows']
    m = pick(p) if reset else set(rows[1])
    common = p.base&m
    all_names = m|p.base
    new = all_names-set(rows[2])
    for j in new:
        why[j] = 1
    for j in common:
        why[j] = 2
    s['confirmed'] = (s['confirmed']&all_names)|(common-new)
    for z,pool in enumerate((p.base,m,all_names)):
        rows[z] = {j:rows[z].get(j,i) for j in pool}
    if key=='D':
        return m
    if key=='E':
        return common
    order = p.first+sorted(all_names-set(p.first))
    if key in 'CJ':
        done = set(common) if key=='C' else set()
        lines = [sorted(r,key=lambda j:(r[j],order.index(j))) for r in (rows[0],rows[1])]
        side = 0
        while len(done)<min(3,len(all_names)):
            line = lines[side]
            side = 1-side
            while line and line[0] in done:
                line.pop(0)
            if line:
                done.add(line.pop(0))
        return done
    pool = all_names
    if key in 'BI':
        pool = common|new
        if key=='I':
            pool |= s['confirmed']
        for j in all_names-pool:
            why[j] = 3
    names = [j for j in order if j in pool]
    if key=='F':
        names.sort(key=rows[2].get,reverse=True)
    elif key!='G':
        names.sort(key=lambda j:(rows[2][j],j not in old))
    return set(names[:3])

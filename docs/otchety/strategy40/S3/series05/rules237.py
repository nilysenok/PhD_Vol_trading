import numpy as np
from daily3 import take

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if p.meeting:
        s.clear()
        return p.base
    from daily3 import frame
    def peak(j):
        a = d['c'][:i,j][d['fresh'][:i,j]][-127:]
        return p.valid[j] and len(a)==127 and a[-1]>max(a[:-1])
    team = old.copy()
    def reserve():
        if old.sum()==3:
            seq = np.argsort(-np.where(p.valid,p.x,-np.inf),kind='stable')
            team[seq[old[seq]][-1]] = False
    pool = take(p)
    lead = p.pace[0] if len(p.pace) else None
    if s:
        if 'waiting' not in s:
            return
        j = s['waiting']
        if key=='C':
            if (fills[-9:,j]>0).any():
                trace[j] = 5
                del s['waiting']
            elif not peak(j):
                trace[j] = 4
                del s['waiting']
                team[j] = False
                return team
            return
        if key=='J':
            cancel = not peak(j)
            ready = True
        else:
            cancel = not pool[j]
            if key in 'AG':
                ready = lead is not None and lead!=s['leader']
            else:
                cancel |= not d['hour_k'][i-1,:,j].all()
                ready = d['c'][i-1,j]>d['c'][i-2,j]
        if cancel or ready:
            del s['waiting']
            trace[j] = 4 if cancel else 3
            if not cancel:
                if key in 'GI':
                    reserve()
                team[j] = True
                return team
        return
    q = frame(d,i-1)
    for j in p.first[:3]:
        if not pool[j] or old[j]:
            continue
        if key in 'ADG':
            if lead is None or j not in q.first[3:]:
                continue
        elif key in 'BEI':
            ends = d['hour_k'][i-2:i,:,j].ravel()[-10:]
            if not ends[-1] or ends.all():
                continue
        elif not peak(j):
            continue
        s['leader'] = lead
        if key not in 'DEF':
            s['waiting'] = j
        trace[j] = 1
        if key in 'GI':
            return
        reserve()
        if key in 'CDEF':
            team[j] = True
            trace[j] = 2
        return team

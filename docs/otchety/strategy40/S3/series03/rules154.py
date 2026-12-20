from daily3 import frame,take,empty,delayed
import numpy as np


def schedule(d):
    r,m = empty(d,'ABCHG')
    last = prev = pair = gap = None
    ready = False
    due = 0
    age = None
    for i in np.flatnonzero(d['row']):
        p = frame(d,i)
        selection = take(p)
        init = not d['row'][i-1]
        changes = set(r) if init else set()
        if p.lead is not None and p.lead!=last:
            last = p.lead
            changes.add('H')
            if prev is not None:
                gap = i-prev
            prev = i
            if age is None:
                changes.add('G')
            if not init:
                if i>=due:
                    changes.add('A')
                    if gap is not None:
                        due = i+gap
                if pair is None:
                    pair = last
                elif last!=pair:
                    changes.add('B')
                    pair = None
                ready = True
        if age is not None and i>=age:
            changes.add('G')
        if 'G' in changes and gap is not None:
            age = i+gap
        if ready and (selection&~r['C'][i-1]&p.active).any():
            changes.add('C')
            ready = False
        for k in r:
            m[k][i] = k in changes
            r[k][i] = selection if k in changes else r[k][i-1]
    return delayed(d,r,m)

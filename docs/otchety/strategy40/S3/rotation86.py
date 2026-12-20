"""Construct decisions by event time for each lag, then replay both order engines."""
import numpy as np
import author70
import peer70
from panel70 import demand


def schedule(key,g,policy,stats,delays,peer=False):
    live = g['k']
    opening = g['o']
    actual = g['right'].copy()
    state = live.copy()
    extension = np.zeros_like(live)
    source = np.full(live.shape,-1,dtype=np.int8)
    waits = {}
    pending = np.zeros(17,bool)
    valid = np.isfinite(opening)
    hold = np.zeros(17,bool)
    denied = np.zeros_like(live)
    months = g['month']
    entry,exit_ = delays if delays is not None else (1,1)
    if delays is not None:
        if peer:
            q = peer70.PositionQueue(opening,state,actual,months,entry,exit_,False)
        else:
            q = author70._Queue(17)
            orders = np.zeros_like(live,dtype=np.int8)
            fills = np.zeros_like(orders)
    model = np.zeros_like(live)
    total = 0
    continuing = np.zeros(17,bool)

    def closing(i):
        if peer:
            q.observe_close(i,i%9==8)
        else:
            q.close(i,valid[i],state[i],actual[i],entry,exit_,orders[i])

    for t in range(len(live)):
        if delays is not None:
            if t and t%9==0:
                closing(t-1)
            hold = q.position if peer else q.held
            pending = q.sell_at>=0
        rollover = t>0 and months[t]!=months[t-1]
        if rollover:
            continuing,pairs = policy.selection(key,t,hold,pending,actual[t-1],g,stats)
            waits = {j:(i,None) for i,j in pairs}
            for i,j in pairs:
                source[t,j] = i
            total += len(pairs)
            extension[t] = continuing
        elif t:
            extension[t] = extension[t-1]
        actual[t] |= extension[t]
        if delays is not None:
            if peer:
                if rollover or not t:
                    q.rollover(t)
                q.fill_opening(t)
            else:
                if rollover:
                    q.change_right(t,actual[t-1],actual[t],state[t-1],True,entry,exit_,False)
                q.opening(t,opening[t],actual[t],fills[t])
            if t%9:
                closing(t-1)
        continuing &= live[t]
        state[t] &= ~extension[t] | continuing
        if delays is None:
            hold = hold & (~valid[t] | (state[t]&actual[t]))
        for j,(i,sold) in list(waits.items()):
            if sold is None and not hold[i]:
                sold = t
                waits[j] = i,sold
            if sold is not None and (key!='B' or (t//9>sold//9 and g['end'][t])):
                del waits[j]
            else:
                state[t,j] = False
                denied[t,j] = True
        if delays is None:
            candidates = np.flatnonzero(~hold&valid[t]&state[t]&actual[t])
            hold[candidates[:3-int(hold.sum())]] = True
            model[t] = hold
    if delays is not None:
        closing(len(live)-1)
        expected = q.fills if peer else fills
    else:
        expected = model
    return state,actual,expected,extension,source,denied,total

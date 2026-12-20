"""Common state contract. Signal updates at observed closes, never on a missing bar."""
import numpy as np


def carry(n, times, buy, sell):
    events = np.zeros(n + 1, np.int8)
    events[times + 1] = np.where(sell, -1, buy)
    last = np.maximum.accumulate(np.where(events, np.arange(n+1), 0))
    return events[last[1:]] > 0


def expand(o, c, k, end, rules, peer=False):
    valid = np.isfinite(c)
    keys = np.flatnonzero(valid)
    output = {}
    for name, (times, buy, sell) in rules.items():
        if not (len(times) == len(buy) == len(sell) and np.all(np.diff(times) > 0)
                and np.all(valid[times]) and np.all(times >= 0)):
            raise ValueError(name)
        if peer:
            events = dict(zip(times, zip(buy, sell)))
            a = b = d = False
            mat = np.zeros((3, len(o)), bool)
            for i in range(len(o)):
                if valid[i]:
                    on, off = events.get(i, (False, False))
                    a = (a or on) and not off
                    if len(name) == 1:
                        b = (b or k[i]) and not off
                        d = (d or on) and (not end[i] or k[i])
                mat[:, i] = a, b, d
            output[name] = mat[0]
            if len(name) == 1:
                output[name+'0'], output[name+'1'] = mat[1:]
        else:
            output[name] = carry(len(o), times, buy, sell)
            if len(name) == 1:
                up = np.zeros(len(o), bool)
                down = up.copy()
                up[times], down[times] = buy, sell
                output[name+'0'] = carry(len(o), keys, k[keys], down[keys])
                output[name+'1'] = carry(len(o), keys, up[keys], end[keys] & ~k[keys])
    return output

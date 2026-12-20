import math
import numpy as np
from daily3 import pick

def prior(d,held,fills):
    t = len(held)//9-1
    prices = d['hour_o'][t]
    closes = d['hour_c'][t]
    amount = fees = 0.
    for j in range(17):
        if not any(held[-10:,j]):
            continue
        old = None
        for u in range(9):
            if not math.isfinite(prices[u,j]):
                continue
            if held[-10+u,j]:
                if old is None:
                    history = d['hour_c'][:t,:,j].ravel()
                    old = next(c for c in reversed(history) if math.isfinite(c))
                amount += math.log(prices[u,j]/old)
                amount += math.log1p(d['hour_div'][t,u,j]/prices[u,j])
            if held[-9+u,j]:
                amount += math.log(closes[u,j]/prices[u,j])
            if fills[-9+u,j]:
                fees += .0005
            old = closes[u,j]
    return amount-fees,fees

LIVE = 'ABCDE'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if key in ('B','E','F'):
        if not p.meeting:
            return
        if key=='F':
            t = s.get('date')
            s['date'] = i
            if t and 3 in d['previous'][t]:
                why[p.lead] = 4
            else:
                return p.base
            return
        out = set(p.base)
        for former,new in zip(sorted(old-p.base),sorted(p.base-old)):
            if former not in actual&p.active or new not in p.active:
                continue
            tape = p.orders if key=='B' else fills
            stop = False
            for u in range(len(tape)-1,-1,-1):
                if not d['hour_k'][u//9,u%9,new]:
                    break
                if tape[u,new]==1:
                    stop = True
                    break
            why[new] = 1+int(stop)
            if stop:
                out = (out-{new})|{former}
        return out
    if s:
        value,charge = prior(d,held,fills)
        if key=='C':
            s['result'] += value
            if p.meeting:
                negative = round(s.pop('result'),10)<0
                if negative:
                    why[p.lead] = 3
                    return
        else:
            if 'removed' in s:
                sales = set(np.where(fills[-9:]<0)[1])
                if sales&s.pop('removed'):
                    s['balance'] = -charge if key=='A' else 0.
            if 'balance' in s:
                s['balance'] += value
                if round(s['balance'],10)<=0:
                    if p.meeting:
                        why[p.lead] = 5
                    return
                s.clear()
    if p.meeting:
        if key=='C':
            if old-p.base and p.base-old:
                s['result'] = 0.
        elif (old-p.base)&actual&p.active:
            s['removed'] = (old-p.base)&actual&p.active
        return p.base

import math
import numpy as np


LIVE = 'ABCDEF'


def flows(d,j,start,held,fills,skip=False):
    n = len(held)
    prices = [d['hour_'+key][:n//9,:,j].ravel() for key in ('o','c','div')]
    o,c,div = prices
    good = np.flatnonzero(np.isfinite(o))
    lo = np.searchsorted(good,start)
    indexes = np.flatnonzero((held[good,j]!=0)|(fills[good,j]!=0)) if skip else range(lo,len(good))
    for k in indexes:
        t = good[k]
        time = t//9
        night = day = extra = 0.
        if k and held[good[k-1],j]:
            prior = good[k-1]
            extra = math.log1p(div[t]/o[t])
            if prior//9!=time:
                night = math.log(o[t]/c[prior])
            else:
                day = math.log(o[t]/c[prior])
        if held[t,j]:
            day += math.log(c[t]/o[t])
        charge = 0.0005 if fills[t,j] else 0.
        yield time,night,day,extra,charge


def review(d,p,key,s,old,held,fills,trace):
    if not p.meeting:
        return None
    s.setdefault('spent',{})
    origins = s.setdefault('start',{})
    out = p.base.copy()
    if key in 'BE' and not p.init:
        for j in p.base-p.prev:
            if held[-1,j] or -1 not in fills[:,j]:
                continue
            credit = -s['spent'].get(j,0.)
            for time,night,intra,cash,fee in flows(d,j,0,held,fills,skip=True):
                credit += intra-fee
                if key=='E':
                    credit += night+cash
            if round(credit,10)<.001:
                out.discard(j)
                trace[j] = 2
            else:
                s['spent'][j] = s['spent'].get(j,0.)+.001
                trace[j] = 1
    elif key in 'ACDF':
        for a,b in zip(sorted(old-p.base),sorted(p.base-old)):
            if a not in p.active or not held[-1,a]:
                continue
            start = origins[a] if key in 'AD' else np.where(fills[:,a]==1)[0][-1]
            amount = 0.
            found = False
            days = {}
            for time,night,intra,cash,fee in flows(d,a,start,held,fills):
                full = night+intra+cash-fee
                if key=='C' and round(night,10)<0:
                    found = True
                    amount = 0.
                if key=='F':
                    days[time] = days.get(time,0.)+full
                amount += night-fee if key=='A' else full
            if key=='F':
                amount = 0.
                for v in days.values():
                    if round(v,10)<0:
                        found = True
                        amount = 0.
                    amount += v
            if key in 'CF' and not found:
                trace[a] = 3
                continue
            if round(amount,10)<(.001 if key in 'AD' else 0.):
                out.discard(b)
                out.add(a)
                trace[a] = 2
            else:
                trace[a] = 1
    s['start'] = {j:origins.get(j,len(held)) for j in out}
    return out

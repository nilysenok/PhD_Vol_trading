import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


def trigger(d,p,kind,j,at,held,fills):
    y = p.day-1
    date = y-int(kind=='B')
    if at//9!=date or not all(d['fresh'][u,j] for u in range(date,p.day)):
        return None
    paid = np.round(d['hour_o'][date,at%9,j],12)
    c = np.round(d['c'][date,j],12)
    if kind=='A':
        return True if paid>c else None
    if kind=='C':
        records = [np.round(v,12) for v in d['hour_c'][date,:,j][at%9:]
                   if np.isfinite(v) and v>0]
        if c<=paid and records and max(records)>paid:
            return max(records)
    else:
        for v in d['hour_o'][y,:,j]:
            if np.isfinite(v) and v>0:
                return c if c>np.round(v,12) and paid>np.round(v,12) else None


def ready(d,p,kind,j,at,mark):
    t = p.day-1
    if not d['fresh'][t,j]:
        return False
    close = np.round(d['c'][t,j],12)
    if kind=='A':
        mark = np.round(d['hour_o'][at//9,at%9,j],12)
    return close>mark or (kind=='B' and close==mark)

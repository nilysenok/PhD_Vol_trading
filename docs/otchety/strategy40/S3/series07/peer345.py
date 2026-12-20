import numpy as np

LIVE = "ABCDEFGIJ"


from restart6 import act


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


def trigger(d,p,kind,j,at,held,fills):
    value=d['hour_c'][p.day-1,-1,j]
    cost=d['hour_o'][divmod(at,9)][j]
    if np.isfinite(value) and 0<np.round(value,12)<np.round(cost,12):
        return at


def ready(d,p,kind,j,at,mark):
    limit=np.round(d['hour_o'][divmod(mark,9)][j],12)
    day=p.day-1
    closes=d['hour_c'][:,:,j]
    def high(x):
        return np.isfinite(x) and np.round(x,12)>limit
    if kind=='C':
        end=closes[day-1,8]
        return (day>at//9 and np.isfinite(end) and 0<np.round(end,12)<=limit
                and high(d['hour_o'][day,0,j]) and high(closes[day,0]))
    seen=False
    for hour in range(9):
        if 9*day+hour<at:
            continue
        if high(closes[day,hour]):
            if kind=='A':
                return True
            seen=True
        elif seen:
            return False
    return seen

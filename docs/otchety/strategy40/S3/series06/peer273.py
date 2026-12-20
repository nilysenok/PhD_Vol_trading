import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from peer271 import seen


def trigger(d,p,kind,j,at,held,fills):
    day = p.day-1
    start,h = divmod(at,9)
    paid = np.round(d['hour_o'][start,h,j],12)
    if kind=='B':
        if not d['fresh'][day,j] or np.round(d['c'][day,j],12)>paid:
            return None
        for y in range(day-1,start-1,-1):
            if d['fresh'][y,j] and np.round(d['c'][y,j],12)>paid:
                return paid
        return None
    if kind=='A':
        for y in range(start,p.day):
            for x in seen(d,y,j,h if y==start else 0).values():
                if x!=paid:
                    return paid if x<paid and y==day else None
    else:
        sequence = []
        for v in seen(d,day,j,h if day==start else 0).values():
            if v!=paid and (not sequence or (v>paid)!=sequence[-1]):
                sequence.append(v>paid)
        if len(sequence)>=3:
            return paid


def ready(d,p,kind,j,at,mark):
    i = p.day-1
    if kind!='C':
        return d['fresh'][i,j] and mark<np.round(d['c'][i,j],12)
    q = seen(d,i,j,max(0,at-9*i))
    return len(q)==9 and min(q.values())>mark

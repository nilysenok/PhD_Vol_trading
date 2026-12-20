import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from peer271 import seen


def day(d,p,j,when):
    i = p.day-1
    close = seen(d,i,j,max(0,when-i*9))
    return {t:(np.round(d['hour_o'][i,t,j],12),v) for t,v in close.items()}


def trigger(d,p,kind,j,at,held,fills):
    rows = day(d,p,j,at)
    if not rows:
        return None
    first = rows[min(rows)][0]
    if kind=='C':
        if all(t in rows for t in (6,7,8)) and rows[8][1]<=first<rows[6][1]:
            return True
        return None
    count = 0
    for t in range(1,9):
        if t in rows and t-1 in rows:
            left,right = rows[t-1][1],rows[t][0]
            if kind=='A' and right<first<left:
                return left
            if kind=='B' and left>right:
                count += 1
                if count==2 and rows[max(rows)][1]>first:
                    return True
                continue
        count = 0


def ready(d,p,kind,j,at,mark):
    v = day(d,p,j,at)
    if kind=='A':
        return any(q>mark for _,q in v.values())
    if kind=='B':
        return len(v)==9 and all(v[a][1]<=v[a+1][0] for a in range(8))
    if set((6,7,8))<=set(v):
        a,b,c = [v[u][1] for u in (6,7,8)]
        return a<b<c and a<=v[min(v)][0]<c
    return False

import numpy as np
from restart6 import act

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    return act(d,p,key,s,old,held,fills,why,trigger,ready)


from peer271 import seen


def day(d,t,j,at,opposite):
    data = seen(d,t,j,max(0,at-9*t))
    if len(data)!=9:
        return False
    openings = np.round(d['hour_o'][t,:,j],12)
    votes = sum(openings[u]<value for u,value in data.items())
    if opposite:
        return votes in (1,2,3,4) and openings[0]<data[8]
    return votes>4 and openings[0]>data[8]


def trigger(d,p,kind,j,at,held,fills):
    t = p.day-1
    start,h = divmod(at,9)
    high = prior = np.round(d['hour_o'][start,h,j],12)
    if not d['fresh'][t,j] or np.round(d['c'][t,j],12)<=prior:
        return None
    if kind=='C':
        return True if day(d,t,j,at,False) else None
    days = []
    check = False
    for i in range(start,p.day):
        if not d['fresh'][i,j]:
            return None
        price = np.round(d['c'][i,j],12)
        if kind=='A' and price<=prior:
            return (prior,None) if i==t and i-start>=2 else None
        if price>high:
            high = price
            days.append(i)
            check = len(days)>=2 and days[-2]+1<i
        elif prior>price:
            if kind=='B' and check and i==t:
                return high,days[-1]-days[-2]
            check = False
        prior = price


def ready(d,p,kind,j,at,mark):
    if kind=='C':
        return day(d,p.day-1,j,at,True)
    h,spacing = mark
    previous = None
    for i in range(at//9,p.day):
        if d['fresh'][i,j]:
            price = np.round(d['c'][i,j],12)
            if price>h:
                if kind=='A' or (previous is not None and i-previous<=spacing):
                    return True
                h,previous = price,i
    return False

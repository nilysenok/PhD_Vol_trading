import numpy as np


def signals(o,h,l,c,k,end):
    events = np.zeros((3,len(k)),bool)
    waiting = False
    for i,live in enumerate(k):
        if not live:
            waiting = False
            continue
        if not waiting:
            base = max(h[i-50:i])
            start = i
            a = b = d = returned = False
            waiting = True
            continue
        age = i-start
        if age>=2 and not a and l[i-2]>l[i-1] and l[i]>l[i-1] and l[i-1]>l[start]:
            a = events[0,i] = True
        if age>=3 and not b:
            bottom = min(l[i],l[i-1],l[i-2])
            top = max(h[i],h[i-1],h[i-2])
            if bottom>base and top-bottom<h[start]-l[start]:
                b = events[1,i] = True
        if c[i]<=base:
            returned = True
        elif returned and age<=9 and not d:
            d = events[2,i] = True
    return {key:(event,np.logical_not(k)) for key,event in zip('ABC',events)}

import numpy as np
from switch3 import drive


def events(stream):
    old = prior = None
    ids = []
    valid = False
    for p in stream:
        j = p.price[0] if len(p.price) else None
        a = b = c = False
        if valid:
            valid = p.fresh[ids].all()
        if j!=old:
            if j is not None and old is not None:
                b = prior==old and p.pace[0] not in (j,old)
                if valid:
                    values = p.close[ids]
                    a = np.log(values[0]/values[1:]).mean().round(12)<floor
                    c = values[0]<low and values[1]>high
            ids = p.price[:4]
            valid = len(ids)==4
            floor = low = np.inf
            high = -np.inf
        if valid:
            values = p.close[ids]
            floor = min(floor,np.log(values[0]/values[1:]).mean().round(12))
            low = min(low,values[0])
            high = max(high,values[1])
        old,prior = j,p.lead
        yield p,(a,b,c)


def schedule(d):
    return drive(d,events)

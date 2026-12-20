from switch3 import drive
import numpy as np


def events(stream):
    old = set()
    q = None
    used = False
    next3 = set()
    for f in stream:
        rank = f.price
        winners = set() if not len(rank) else set(rank[f.x[rank]==f.x[rank[0]]])
        same = len(winners)==1 and old==winners
        if not same:
            used = False
        a = same and not used and f.lead is not None
        used |= f.lead is not None
        b = len(winners)==1 and len(old)>1 and q in old and q in winners
        side = set(rank[1:4])
        c = same and len(side)==len(next3)==3 and len(side-next3)>=2
        old,q,next3 = winners,f.pace[0] if len(rank) else None,side
        yield f,(a,b,c)


def schedule(d):
    return drive(d,events)

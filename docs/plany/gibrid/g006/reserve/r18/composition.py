"""Exact measured composition on a strictly completed common state."""
from fractions import Fraction as Q
from math import isfinite
from constants import NAMES
from rational_sum import tree_sum
from calendar_axis import Axis as Clock


def vector(measures):
    if set(measures)!=set(NAMES):raise ValueError('incomplete composition panel')
    shares={}
    for name in NAMES:
        rv,jump=measures[name]
        if not all(isinstance(v,float) and isfinite(v) for v in (rv,jump)):
            raise ValueError('missing or nonfinite measured input')
        if rv<=0 or not 0<=jump<=rv:raise ValueError('impossible measured composition')
        shares[name]=Q(jump)/Q(rv)
    common=tree_sum(shares.values())
    raw={name:shares[name]-(common-shares[name])/16 for name in NAMES}
    if tree_sum(raw.values()):raise ArithmeticError('raw relative shares not centered')
    return {name:float(raw[name]) for name in NAMES}


class Axis(Clock):
    def __init__(self,rows):
        rows=list(rows);super().__init__(rows)
        self.jump={(r['ticker'],r['date']):r.get('jump') for r in rows}

    def prefix(self,cut):
        return Axis(dict(ticker=name,date=s,rv=y,jump=self.jump[name,s])
                    for name,values in self.data.items() for s,y in values if s<cut)

    def state(self,s,cut,counts=None):
        # Never tests presence on s, or searches backwards for a more complete day.
        if not self.ready(s,cut,counts):return dict(ready_T=False,d='',z=dict.fromkeys(NAMES))
        last={n:self.last(n,s) for n in NAMES};d=last[NAMES[0]][0]
        if not d<s:raise ArithmeticError('uncompleted composition state')
        z=vector({n:(last[n][1],self.jump[n,d]) for n in NAMES})
        return dict(ready_T=True,d=d,z=z)

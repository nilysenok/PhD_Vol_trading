"""Yesterday's relative state under one size-matched auction gap."""
from dataclasses import replace
from .daily import sources
from .auction import GROUPS,PAIRS,opening,movement as detail2
from rules85 import matched
FILES=('auction.py','../rules84.py','../rules85.py')


def rules(p):
    z=sources(p)
    d=opening(p)
    e=d.signal&z['base']
    tests=[z['level'] < -z['sd'],z['level']>z['sd'],
           (abs(z['x'])<=z['s'])&(abs(z['r'])<=z['t']),e]
    return {k:replace(d,signal=e,accept=e&w) for k,w in zip('ABCD',tests)}

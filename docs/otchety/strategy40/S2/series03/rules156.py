"""Current observable resumption versus complete final-hour quotations."""
from .rules145 import ratio
from .night import events,starts,books,filtered as detail2,normal as checks
FILES=('rules145.py',)
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def availability(p):
    full=p.present[:,:,40:46].all(2)
    gap=~p.present[:,:,34:40].all(2)
    return [~p.present[:,:,44],full,full&gap&(ratio(p,40)>=1)]


def rules(p):
    z,s,e=events(p)[0]
    return books(p,z,s,starts(p,e),availability(p))

"""Known-event indicator separate from the unchanged cash amounts."""
from unittest.mock import patch
import sys
import live3
from payfields173 import archive
from paylock173 import confirmed,payout100

original = live3.compare


def signal(n,d,g,*args):
    assert n==173 and 'known' in g
    known = g['known'].reshape(d['hour_div'].shape)
    return original(n,dict(d,hour_div=known),g,*args)


def grid(f):
    g = payout100.grid(f)
    with archive(130,'A') as z:
        confirmed(g,z['main_paid'],z['main_known'])
    return g


def setup(stack):
    live3.setup(stack)
    stack.enter_context(patch.object(live3.flow3.r,'grid',grid))
    stack.enter_context(patch.object(live3,'compare',signal))


if __name__=='__main__':
    live3.s.main(int(sys.argv[1]),sys.argv[2],setup)

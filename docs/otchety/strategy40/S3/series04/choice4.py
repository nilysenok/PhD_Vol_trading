"""Preserve 190D without allowing its expired names to reopen. Other books allow returns."""
from unittest.mock import patch
import sys
import numpy as np
from flow4 import s
import dev4
import gate4
import live3
import livecheck3


def setup(stack):
    live3.setup(stack)
    regular,rank = s.book70,live3.dated148.r.rank
    base = live3.compare
    cache = {}
    def choices(n,f,g):
        names,marks,idx = rank(n,f,g)
        cache['deny'] = ~names['H'].repeat(9,axis=0)
        return names,marks,idx
    def book(f,g,signal,key,lag):
        if key!='D':
            return regular(f,g,signal,key,lag)
        with gate4.restrict(cache['deny']):
            w,x,details = regular(f,g,signal,key,lag)
        for k in ('orders','fills'):
            assert not (x[k][cache['deny']]>0).any()
        return w,x,details
    def simulate(n,d,g,core,key,lag):
        if key!='D':
            return base(n,d,g,core,key,lag)
        with gate4.restrict(~core[0].repeat(9,axis=0)):
            return base(n,d,g,core,key,lag)
    stack.enter_context(patch.object(live3.dated148.r,'rank',choices))
    stack.enter_context(patch.object(s,'book70',book))
    stack.enter_context(patch.object(live3,'compare',simulate))
    stack.enter_context(patch.object(s.series,'calc',dev4.calc))


def check(n,d,cuts):
    gate4.check(n,d,'D',cuts)
    livecheck3.check(n,d,'ABCEF',cuts)


def compare(n,d,g,core,key,lag):
    return (gate4 if key=='D' else live3).compare(n,d,g,core,key,lag)


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)

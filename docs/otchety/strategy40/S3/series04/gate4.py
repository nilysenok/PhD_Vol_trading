"""An out-of-list position can be sold, but never opened again before readmission."""
from unittest.mock import patch
import sys
import numpy as np
from flow4 import s
import live3
from gate189 import restrict
from livecheck3 import market,data


def compare(n,d,g,core,key,lag):
    block = ~core[0].repeat(9,axis=0)
    with restrict(block):
        sim = live3.compare(n,d,g,core,key,lag)
    if 'held' in sim:
        for x in ('orders','fills'):
            assert not (sim[x][block]>0).any()
    return sim


def setup(stack):
    live3.setup(stack)
    regular,rank = s.book70,live3.dated148.r.rank
    cache = {}
    def choices(n,f,g):
        names,marks,idx = rank(n,f,g)
        cache['deny'] = ~names['H'].repeat(9,axis=0)
        return names,marks,idx
    def book(f,g,signal,key,lag):
        if key in ('K0','K1','H'):
            return regular(f,g,signal,key,lag)
        with restrict(cache['deny']):
            w,x,details = regular(f,g,signal,key,lag)
        for k in ('orders','fills'):
            assert not (x[k][cache['deny']]>0).any()
        return w,x,details
    stack.enter_context(patch.object(live3.dated148.r,'rank',choices))
    stack.enter_context(patch.object(s,'book70',book))
    # live3.setup also computes simulations with compare, so guard each invocation.
    base = live3.compare
    def simulate(n,d,g,core,key,lag):
        with restrict(~core[0].repeat(9,axis=0)):
            return base(n,d,g,core,key,lag)
    stack.enter_context(patch.object(live3,'compare',simulate))


def check(n,d,keys='ABCDEF',cuts=(12,28,63,139)):
    g = data(d)
    rights,events = live3.dated148.schedule(148,d)
    core = rights['C'],events['C']
    block = ~core[0].repeat(9,axis=0)
    for key in keys:
        for lag in ((1,1),(2,1),(1,2),(2,2)):
            result = compare(n,d,g,core,key,lag)
            book = result['team'].repeat(9,axis=0)
            with restrict(block):
                for mod in (live3.author70,live3.peer70):
                    ref = mod.execute(g['o'],g['k'],book,live3.dated148.clock(book),*lag)
                    for k,v in ref.items():
                        np.testing.assert_array_equal(result[k],v)
            for i in cuts:
                clip = {k:v[:i+1].copy() for k,v in d.items()}
                for k in ('hh','c','hour_c','hour_o'):
                    clip[k][i] = np.nan
                for k in ('passed','fresh','k','hour_div'):
                    clip[k][i] = 0
                clip['hour_k'][i] = clip['hour_k'][i-1,8]
                rr,ee = live3.dated148.schedule(148,clip)
                cut = rr['C'],ee['C']
                for x,y in zip(cut,core):
                    np.testing.assert_array_equal(x,y[:i+1])
                other = compare(n,clip,data(clip),cut,key,lag)
                for k in ('team','event','reasons'):
                    np.testing.assert_array_equal(result[k][:i+1],other[k])


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)

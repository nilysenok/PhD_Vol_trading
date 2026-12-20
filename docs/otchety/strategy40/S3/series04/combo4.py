"""Two main-only controls per candidate in addition to the signed H control."""
from unittest.mock import patch
import sys
import numpy as np
from flow4 import flow3,s
import dev4,gate4,live3
from live3 import dated148


def controls(stack):
    flow3.setup(stack)
    cache = {}
    def rank(n,f,g):
        days = f.ds.to_numpy(dtype='datetime64[D]').astype(int)
        d = dict(hh=f.hh,c=f.close,k=f.on.astype(bool),passed=f.passed,row=f.row,
                 week=(days+3)//7,month=g['month'][::9],fresh=f.fresh)
        for field in ('o','c','k','div'):
            d['hour_'+field] = g[field].reshape(-1,9,17)
        base,alarms = dated148.schedule(148,d)
        core = base['C'],alarms['C']
        rights,marks = {'H':core[0]},{'H':core[1]}
        for key in 'ABCDEFGIJ':
            sim = live3.compare(n,d,g,core,key,(1,1))
            rights[key],marks[key] = sim['team'],sim['event']
            cache[key] = sim
        cache.update(d=d,core=core,n=n)
        return rights,marks,np.flatnonzero(f.row)
    def book(f,g,signal,key,delays):
        if key in ('K0','K1','H'):
            return dated148.book(f,g,signal,key,delays)
        sim = cache[key]
        if 'held' in sim and delays!=(1,1):
            sim = live3.compare(cache['n'],cache['d'],g,cache['core'],key,delays)
        g['right'] = np.repeat(sim['team'],9,axis=0)
        w,x,details = dated148.book(f,g,signal,key,delays)
        for k in ('orders','fills','held'):
            if k in sim:
                np.testing.assert_array_equal(x[k],sim[k],err_msg=key+k)
        x.update(rights=g['right'],events=sim['event'],reasons=sim['reasons'])
        return w,x,details
    stack.enter_context(patch.object(dated148.r,'rank',rank))
    stack.enter_context(patch.object(s,'book70',book))


def setup(stack):
    stack.enter_context(patch.object(live3,'setup',controls))
    gate4.setup(stack)
    stack.enter_context(patch.object(s.series,'calc',dev4.calc))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)

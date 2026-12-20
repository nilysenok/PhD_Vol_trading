"""Complete each day's opening queue before determining eligibility for tomorrow's meeting."""
import numpy as np
from unittest.mock import patch
import sys
import flow3
from flow3 import dated148,s,r
import rules161,peer161


def forecast(d,g,marks,key,delays):
    assert not ((g['k'][1:]!=g['k'][:-1])&~np.isfinite(g['o'][1:])).any(), 'missing close'
    a,b = [z.run(d,g,marks,key,delays) for z in (rules161,peer161)]
    assert a.keys()==b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k],b[k],err_msg=key+k)
    team = a['team']
    assert team.sum(1).max()<=3 and not team[~d['row']].any()
    assert not ((team[1:]!=team[:-1]).any(1)&~marks[1:]).any()
    return a


def setup(stack):
    flow3.setup(stack)
    cache = {}
    def rank(n,f,g):
        assert n==161
        days = f.ds.to_numpy(dtype='datetime64[D]').astype(int)
        d = dict(hh=f.hh,c=f.close,k=f.on.astype(bool),passed=f.passed,row=f.row,
                 week=(days+3)//7,month=g['month'][::9],fresh=f.fresh)
        base,alarms = dated148.schedule(148,d)
        marks = alarms['C']
        rights = {'H':base['C']}
        for key in 'ABCDE':
            cache[key] = forecast(d,g,marks,key,(1,1))
            rights[key] = cache[key]['team']
        cache.update(d=d,marks=marks)
        return rights,dict.fromkeys(rights,marks),np.flatnonzero(f.row)
    def book(f,g,signal,key,delays):
        if key in ('K0','K1','H'):
            return dated148.book(f,g,signal,key,delays)
        sim = cache[key]
        if key in 'AE' and delays!=(1,1):
            sim = forecast(cache['d'],g,cache['marks'],key,delays)
        g['right'] = np.repeat(sim['team'],9,axis=0)
        w,x,details = dated148.book(f,g,signal,key,delays)
        for k in ('orders','fills','held'):
            if k in sim:
                np.testing.assert_array_equal(x[k],sim[k],err_msg=key+k)
        x.update(rights=g['right'],protection=sim['protection'])
        return w,x,details
    stack.enter_context(patch.object(dated148.r,'rank',rank))
    stack.enter_context(patch.object(s,'book70',book))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)

"""Intraday observations by calendar day and an independent tally of prior opportunity sets."""
from unittest.mock import patch
import importlib
import sys
import numpy as np
import trace3
from flow3 import dated148,series,s


def twice(n,d):
    a,b = [importlib.import_module(tag+str(n)).collect(d) for tag in ('rules','peer')]
    for x,y in zip(a,b):
        assert x.keys()==y.keys()
        for k in x:
            np.testing.assert_array_equal(x[k],y[k],err_msg=k)
    r,m,marks = a
    assert r.keys()==m.keys() and set('ABCH')<=set(r)
    for k in r:
        assert r[k].sum(1).max()<=3 and not r[k][~d['row']].any()
        assert not ((r[k][1:]!=r[k][:-1]).any(1)&~m[k][1:]).any()
    return a


def setup(stack):
    trace3.setup(stack)
    old = series.calc
    memo = {}
    def ranking(n,f,g):
        days = f.ds.to_numpy(dtype='datetime64[D]').astype(int)
        d = dict(hh=f.hh,c=f.close,k=f.on.astype(bool),passed=f.passed,row=f.row,
                 week=(days+3)//7,month=g['month'][::9],fresh=f.fresh)
        for k in ('o','c','k'):
            d['hour_'+k] = g[k].reshape(-1,9,17)
        r,m,marks = twice(n,d)
        for key,z in marks.items():
            memo[key] = {}
            assert z.shape==d['hh'].shape and not z[~f.row].any()
            for h,t in (('h1',f.ds.year<2019),('h2',f.ds.year>=2019)):
                a = z[t&f.row]
                v = a[a>0]
                seen = a.any(1)
                months = f.ds[t&f.row].to_period('M')
                memo[key][h] = dict(cases=int(len(v)),issuers=int(a.any(0).sum()),
                    months=len(set(months[seen])),minimum=int(v.min()) if len(v) else 0,
                    single=int((v==1).sum()),maximum=int(v.max()) if len(v) else 0)
        return r,m,np.flatnonzero(f.row)
    def run(*args):
        return dict(old(*args),prior_tally=memo)
    stack.enter_context(patch.object(dated148,'rank',ranking))
    stack.enter_context(patch.object(series,'calc',run))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)

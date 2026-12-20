"""Keep the two historical queue observers. Apply current rights with no extra H filter."""
from unittest.mock import patch
import importlib
import sys
import numpy as np
from flow5 import s
import livecheck3
import tickets217
import combo5


def compare(n,d,g,core,key,lag):
    assert not ((g['k'][1:]!=g['k'][:-1])&~np.isfinite(g['o'][1:])).any()
    one,two = [importlib.import_module(tag+str(n)) for tag in ('rules','peer')]
    assert one.LIVE==two.LIVE and key in one.LIVE
    known = dict(d,entry_delay=lag[0])
    a = tickets217.run_first(known,g,core,key,lag,one)
    b = tickets217.run_second(known,g,core,key,lag,two)
    assert a.keys()==b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k],b[k],err_msg=key+k)
    team = a['team']
    assert team.sum(1).max()<=3 and not team[~d['row']].any()
    assert not ((team[1:]!=team[:-1]).any(1)&~a['event'][1:]).any()
    assert not (a['expired']&np.isfinite(g['o'])).any()
    assert not (a['denied']&(a['held'].sum(1)!=3)[:,None]).any()
    matched(a,lag[0])
    return a


def matched(book,delay):
    attempt = book['expired']+book['denied']+(book['fills']>0)
    assert attempt.sum()==book['expired'].sum()+book['denied'].sum()+(book['fills']>0).sum()
    assert not (book['rolled']&attempt).any()
    rows,cols = np.where(book['orders']>0)
    due = rows+delay+(rows%9!=8)
    valid = due<len(attempt)
    seen = np.zeros_like(attempt,dtype=int)
    np.add.at(seen,(due[valid],cols[valid]),1)
    assert (seen[attempt]==1).all()
    return len(rows),int(attempt.sum()),int(book['rolled'].sum())


def check(n,d,keys,cuts):
    with patch.object(livecheck3,'compare',compare):
        livecheck3.check(n,d,keys=keys,cuts=cuts)


def setup(stack):
    combo5.setup(stack)
    stack.enter_context(patch.object(combo5.live3,'compare',compare))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)

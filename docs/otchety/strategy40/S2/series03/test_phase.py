import numpy as np
from test_book import fixture
from book import Scenario,execute,matrices
from series03 import rules138,verify


def example():
    p=fixture()
    p.market=np.full((122,54,4),100.)
    p.close[:,:,45]=np.random.default_rng(138).uniform(99,101,(122,17))
    p.close[120,0,45]=70.
    return p


def test_episode_and_first_night():
    p=example()
    rules=rules138.rules(p)
    after={k+f:getattr(u,f)[120:] for k,u in rules.items()
           for f in ('signal','accept','scale','shock','reference','target')}
    after.update({k+'weight':np.ones_like(v.signal[120:]) for k,v in rules.items()})
    verify.verify138(p,after)
    p.close[120,:,46:]=60
    p.open[121,:,8]=140
    cfg=Scenario()
    for k,r in rules138.rules(p).items():
        assert r.signal[120,0] and not r.signal[-1].any()
        assert np.array_equal(r.signal,rules[k].signal)
        b=execute(p,r,cfg)
        assert b[0]['buy']==46 and b[0]['sell']==(62 if k in 'ABC' else 49)
        cash=matrices(p,b,cfg)['net']
        assert cash.sum()==b['net'].sum()
        if k in 'ABC':
            assert cash[0,0]<0 and cash[1,0]>0

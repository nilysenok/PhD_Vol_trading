"""Synthetic full release and explicit failure modes. No real panels."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from . import experiment as e, model1, verify1


def fake(key,m,*args):
    rng=np.random.default_rng(sum(key.encode()))
    s=m['cut']+np.arange(31)
    names=e.score.RULES[:-2]
    x={k:rng.lognormal(-8,.45,(len(s),17)) for k in names}
    y=rng.lognormal(-8,.8,x['B'].shape)
    y[-1,0]=0
    y[:2,1]=np.nan
    v=np.broadcast_to(s[:,None]+m['h'],y.shape).copy()
    e.source.clock(m,s,y,v)
    for wrong in (s[5],m['end']+1):
        err=v.copy()
        err[5,0]=wrong
        with np.testing.assert_raises_regex(ValueError,'MATURITY'):
            e.source.clock(m,s,y,err)
    return x,s,y,v


def test():
    with TemporaryDirectory() as dev,patch.object(e.source,'read',fake):
        p,u,locks=e.issue(1,Path(dev),({k: {} for k in e.schedule()},),model1,verify1,884)
        assert len(p)==54 and len(u)==6
    logs,names,details=[],[],[]
    for key,packet in p.items():
        x,y,v,a,b=packet
        old={r:[e.score.metrics(y,z)[1][m] for m in e.score.METRICS] for r,z in x.items()}
        for rule in e.score.RULES[-2:]:
            old[rule]=old['L_J']
        personal={(r,n):0. for r in e.score.RULES for n in e.NAMES}
        e.evaluate_block(*packet,old,personal,key,884,logs,names,details)
        if '2015Q1' in key:
            np.testing.assert_array_equal(a,np.broadcast_to(x['L_J'],a.shape))
    assert len(e.decide(logs,details))==300 and len(names)==5100
    with np.testing.assert_raises(ValueError):
        e.compare(a,b*1.1,key)
    for d in details:
        d['breadth']=9
    for row in logs:
        row['win']=int(not row['block'].endswith('Q1'))
    assert sum(t['passed'] for t in e.decide(logs,details))==300
    details[0]['breadth']=8
    assert sum(t['passed'] for t in e.decide(logs,details))==299
    print('SYNTHETIC PASS',len(logs),len(names),'gates and rotations')


if __name__=='__main__':
    test()

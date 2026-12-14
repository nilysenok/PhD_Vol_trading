import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_pareto_check as p


def test_rebuild():
    rows = {k:p.vector(y,'S5',None) for k,y in
            zip('abcd',[[1.,2.,-2.,58.],[1.,2.,-2.,58.],[1.,2.,-1.,58.],[2.,1.,-1.,58.]])}
    out = p.reduce_set(rows,'abcd')
    assert out[:3]==[4,3,['c','d']]
    assert out[4][0]==[1.,['c']] and out[4][1]==[1.,['d']]
    assert all(sum(x)==3 for x in out[-1])
    assert out[-1][0]==[0,2,0,0,1]
    assert p.reduce_set(rows,'ab')[2]==['a','b']
    assert p.reduce_set({},[])[4]==[None]*4
    assert p.vector([None]*4,'S6',None)[2] is None


def test_primary():
    m = dict(years={str(y):1. for y in range(2015,2022)},mera=1.,sharpe_ew=1.5,
             prosadka_pct=-1.,without_best5=.7)
    margin = dict(sharpe=0.,drawdown=0.,measure=0.,years=1.,without_best5=0.)
    g = dict(metrics=m,control=m.copy(),margin=margin,passed=dict.fromkeys(margin,True))
    assert p.criteria(g,'S5')
    m['years']['2016'] = margin['years'] = 0.
    g['passed']['years'] = False
    assert not p.criteria(g,'S5')
    g['control']['mera'] = .9
    with pytest.raises(ValueError):
        p.criteria(g,'S5')


def test_validation():
    assert p.numeric('x') is None and p.numeric('nan') is None
    with pytest.raises(ValueError):
        p.Study(lambda *a,**kw:None).raw(Path(p.__file__),'wrong')
    with pytest.raises(ValueError):
        p.unique([('a',1),('a',1)])
    with pytest.raises(ValueError):
        p.Study(lambda *a,**kw:None).raw(p.ROOT/'../escape','x')

from fractions import Fraction
import pytest
from audit_s606 import balanced,amount,run,SCALES


def make():
    d={}
    for k,value in [('all',3),('2015',4),('2016',2),('X',1),('Y',5)]:
        names=sorted({'X','Y'}-{k})
        n=1 if k.isdigit() else 2
        item=dict(num=str(value),den='1',D=float(value),sign=1)
        d[k]=dict(weight=len(names)*n,inventory=[[t,1,n,n,n] for t in names],
                  sign=1,stable=True,**{s:item.copy() for s in SCALES})
    return d


def check(d):
    balanced(d,{'2015','2016'},{'X','Y'},1)


def test_balance():
    check(make())
    assert amount(dict(num='-1',den='2',D=-.5,sign=-1))==Fraction(-1,2)


@pytest.mark.parametrize('scale',SCALES)
def test_not_close_enough(scale):
    d=make()
    d['2015'][scale].update(num=str(4*10**19+1),den=str(10**19))
    with pytest.raises(ValueError,match='jackknife'):
        check(d)


def test_mass_and_sign():
    d=make()
    d['2016']['inventory'][0][-1]+=1
    with pytest.raises(ValueError,match='cell mass'):
        check(d)
    d=make()
    d['X']['original']['sign']=0
    with pytest.raises(ValueError,match='stability'):
        check(d)


def test_scope():
    with pytest.raises(ValueError,match='scope'):
        run('../s606_01.jsonl')

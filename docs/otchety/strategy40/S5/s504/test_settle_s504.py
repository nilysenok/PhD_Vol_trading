from dataclasses import replace
from fractions import Fraction as Q
import math
from capital05_money import WEIGHT
from r05_adapter import PAPERS
from s504.settle import Observation,effect


def row(yes):
    v=.0007
    return Observation('2017-01-03' if yes else '2017-01-04',PAPERS[0],32,(1,),yes,v,v,Q(v))


def value(r):
    return Q(*map(int,r))


def test_side_deltas():
    yes,no=row(True),row(False)
    for sign,edge in ((1,math.inf),(-1,0.)):
        moved=replace(yes,money=math.nextafter(yes.money,edge))
        result=effect([moved,no])
        assert result['sign']==sign and result['exact_sign']==result['fresh_sign']==0
        assert not result['agreement']
        assert value(result['ratio'])==value(result['prefix'][1])==(Q(moved.money)-Q(yes.money))/Q(WEIGHT)
        assert value(result['prefix'][0])==value(result['within'][1])==0
        reverse=effect([replace(moved,allowed=False),replace(no,allowed=True)])
        assert reverse['sign']==-sign and reverse['exact_sign']==0 and not reverse['agreement']


def test_step_and_empty():
    yes,no=row(True),row(False)
    q=effect([yes,no])
    assert q['agreement'] and q['ratio']==q['fresh']==q['exact']==['0','1']
    different=effect([replace(yes,exact=yes.exact+Q(1,2**70)),no])
    assert different['sign']==0 and different['exact_sign']==1 and not different['agreement']
    assert value(different['within'][1])==-value(different['exact'])
    empty=effect([yes])
    assert all(empty[k] is None for k in ('ratio','prefix','within','exact','agreement'))

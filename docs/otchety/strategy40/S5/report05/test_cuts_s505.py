from fractions import Fraction as Q
import json
from types import SimpleNamespace
import pytest
import pandas as pd

from datetime import date
from s505.coverage import Case,matched
from study05.flow import flat
from report05.cuts import status,verify_effects
from report05.export import lines


def test_status_preserves_denial():
    pos=SimpleNamespace(status='SUPPORTED',sign=1,agreement=True)
    zero=SimpleNamespace(status='SUPPORTED',sign=0,agreement=True)
    sensitive=SimpleNamespace(status='SUPPORTED',sign=1,agreement=False)
    rare=SimpleNamespace(status='INSUFFICIENT',sign=None,agreement=None)
    assert status([rare,zero])=='REJECT'
    assert status([rare,pos])=='INSUFFICIENT'
    assert status([pos,sensitive])=='UNSTABLE'
    assert status([pos,pos])=='POSITIVE'


def test_exact_and_absent():
    def case(day,side,money):
        return Case(date(2019,1,day),'SBER',5,'X',1,1,side,money,1.,Q(1))
    def section(cases):
        return dict(flat(matched('A',cases)),label='A',sides=2,required=True)
    f=pd.DataFrame([section([case(9,1,1.+2**-52),case(10,0,1.)]),section([])])
    verify_effects(f)
    f.loc[0,'prefix']='["0","0"]'
    with pytest.raises(ValueError,match='signed components'):
        verify_effects(f)
    f=pd.DataFrame([section([])])
    f.loc[0,'exact']=0
    with pytest.raises(ValueError,match='missingness'):
        verify_effects(f)


def test_weighted_interaction():
    data=[Case(date(2015,1,5+i),'SBER',8,'Y',1,1,i,x,x,Q(x))
          for i,x in enumerate((0.,4.,5.,6.))]
    unit=dict(flat(matched('C_YY',data)),label='C_YY',sides=4,required=False)
    f=pd.DataFrame([unit])
    verify_effects(f)
    claim=json.loads(f.loc[0,'contrasts'])
    assert [v['signs'][0] for v in claim]==[1,1,1,-1]
    claim[-1]['signs'][0]=1
    f.loc[0,'contrasts']=json.dumps(claim)
    with pytest.raises(ValueError,match='sign classification'):
        verify_effects(f)


@pytest.mark.parametrize('n',[0,499*16+1,23165])
def test_stride(n):
    raw=list(lines(pd.DataFrame(dict(i=range(n)))))
    assert len(raw)<=500
    assert [row[0] for line in raw[1:] for row in json.loads(line)]==list(range(n))


def test_day_first_again_and_evening():
    from report05.cuts import reserve_counts
    c=pd.DataFrame({'n':[3,0]})
    kinds=['FIRST','AGAIN','NIGHT']
    r=pd.DataFrame(dict(kind=kinds,n=[1]*3,accepted=[1]*3,strict=[1,0,0],
                         wanted_lost=[0]*3,own_denial=[0,1,1],wanted=[1]*3))
    h=pd.DataFrame(dict(kind=kinds,n=[1]*3,daylight=[1,1,0],accepted=[1]*3))
    reserve_counts(c,h,r)
    h.loc[2,'daylight']=1
    with pytest.raises(ValueError,match='cash ledgers'):
        reserve_counts(c,h,r)
    h.loc[2,'daylight']=0
    c.loc[0,'n']=2
    with pytest.raises(ValueError,match='cash ledgers'):
        reserve_counts(c,h,r)


def test_empty_cash():
    from report05.cuts import reserve_counts
    c=pd.DataFrame({'n':[0,0]})
    r=pd.DataFrame(columns='kind n accepted strict wanted_lost own_denial wanted'.split())
    h=pd.DataFrame(columns='kind n daylight accepted'.split())
    reserve_counts(c,h,r)
    r.loc[0]=['AGAIN',1,1,1,1,0,1]
    h.loc[0]=['AGAIN',1,1,1]
    c.loc[1]=1
    with pytest.raises(ValueError,match='cash ledgers'):
        reserve_counts(c,h,r)

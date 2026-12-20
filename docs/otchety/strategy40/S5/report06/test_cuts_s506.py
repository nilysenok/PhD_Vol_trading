from types import SimpleNamespace
import json
import pytest
import pandas as pd

from report06.export import binding,lines,study_code,digest,packed,PIN,ALL
from report06.cuts import status,verify_effects,reserve_counts,good,REQUIRED
from s506.coverage import matched
from s506.test_groups_s506 import example
from study06.flow import flat


def test_bind():
    assert digest(packed(study_code()))==PIN
    assert len(ALL)==38 and binding('matrix','01')['trial']=='02'
    assert list(map(len,REQUIRED.values()))==[3,4,4]
    for mode,num in [('cash','02'),('matrix','02'),('R','01')]:
        with pytest.raises(ValueError):
            binding(mode,num)


def test_status_preserves_denial():
    pos=SimpleNamespace(status='SUPPORTED',sign=1,agreement=True)
    zero=SimpleNamespace(status='SUPPORTED',sign=0,agreement=True)
    sensitive=SimpleNamespace(status='SUPPORTED',sign=1,agreement=False)
    rare=SimpleNamespace(status='INSUFFICIENT',sign=None,agreement=None)
    assert status([rare,zero])=='REJECT'
    assert status([rare,pos])=='INSUFFICIENT'
    assert status([pos,sensitive])=='UNSTABLE'
    assert status([pos,pos])=='POSITIVE'


@pytest.mark.parametrize('bad',['sign','fresh','exact','within','prefix','control','matched0_dates'])
def test_exact_and_absent(bad):
    def section(cases):
        return dict(flat(matched('A_T',cases)),label='A_T',book='A_T',control='TA',combined=False,
                    sides=2,required=True)
    f=pd.DataFrame([section(example()),section([])])
    verify_effects(f)
    if bad in ('fresh','sign','exact'):
        f.loc[1,bad]=0
    elif bad in ('within','prefix'):
        f.loc[0,bad]='["0","1"]'
    elif bad=='control':
        f.loc[0,bad]='Q'
    else:
        f.loc[0,bad]=10000
    with pytest.raises(ValueError):
        verify_effects(f)


@pytest.mark.parametrize('n',[0,499*16+1,23165])
def test_stride(n):
    raw=list(lines(pd.DataFrame(dict(i=range(n)))))
    assert len(raw)<=500
    assert [row[0] for line in raw[1:] for row in json.loads(line)]==list(range(n))


def test_price_status():
    x=pd.Series(dict(net=1.,xs=1.,k=0.,clean=1.))
    assert good(x)
    for k in ('net','xs','clean','k'):
        y=x.copy()
        y[k]=-1e-18 if k=='k' else 0
        assert not good(y)


def test_cash():
    c=pd.DataFrame({'n':[0,0]})
    r=pd.DataFrame(columns='n accepted wanted strict denied reserve_denied'.split())
    h=pd.DataFrame(columns='n accepted sale'.split())
    reserve_counts(c,h,r)
    r.loc[0]=[1,1,0,0,0,1]
    h.loc[0]=[1,1,'NOT_FILLED']
    reserve_counts(c,h,r)
    r.loc[1]=[1,1,1,0,1,1]
    h.loc[1]=[1,1,'ON_TIME']
    c.loc[1]=1
    reserve_counts(c,h,r)
    r.loc[1,'reserve_denied']=0
    with pytest.raises(ValueError):
        reserve_counts(c,h,r)

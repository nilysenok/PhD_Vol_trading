import numpy as np
import pytest
import flow7
from diagnostics349 import components,contrast
from nearest349 import describe,nearest,pd
from over309 import packed


def book():
    mask=np.repeat(np.arange(540,624),21)
    months=np.r_[np.full(144,539),mask,623]
    total=len(months)
    data={'months':months}
    for key in ('main_G','main_C','main_P'):
        data[key]=np.zeros((total,17))
    for key in ('rights','main_fills','main_orders'):
        data[key]=np.zeros((total*9,17))
    for key in ('intra','night','fee','interest','gross','payout'):
        data[key]=np.zeros(1765)
    data['main_P'][144:,0]=1.
    return data


def test_reconcile():
    b,h=book(),book()
    for field,v in dict(intra=-.001,night=.003,payout=.004,fee=.002,interest=.0001).items():
        b[field][-1]=v
    b['gross'][-1]=.006
    b['main_G'][-1,0]=17*.006
    b['main_C'][-1,0]=17*.002
    x=components(b,h)
    assert x['clean2']==pytest.approx(0.)
    assert x['total2']==pytest.approx(.4)
    assert x['interest2']==pytest.approx(.01)
    assert x['changed_days1']==0 and x['changed_days2']==1
    r=contrast(b,h)
    assert r['net2']==pytest.approx(x['total2'])
    assert r['mc2']==r['tc2']==1 and not r['ok']
    b['payout'][-1]=0.
    with pytest.raises(AssertionError):
        components(b,h)


def test_same():
    a,b=packed(np.array([0,1])),packed(np.array([1,0]))
    x,y=np.array([1.,-1.]),np.array([-2.,1.])
    records=dict(A=(a,b,a,x),B=(b,a,b,y),C=(a,b,a,x))
    results=nearest(describe(records),pd.DataFrame(index=list(records)))
    for field in ('buy','sell','hour','profit','loss'):
        assert results.at['A','nearest_'+field]=='C'
        assert results.at['C','same_'+field]==1
        assert results.at['B','same_'+field]==0


def test_possible():
    from diagnostics349 import changes
    a,b=book(),book()
    for x in a,b:
        x['state']=np.ones_like(x['rights'],dtype=bool)
        x['main_held']=np.zeros_like(x['rights'],dtype=bool)
    a['payout'][-1]=.003
    a['main_held'][-11:,:2]=True
    a['main_fills'][-11,:2]=1
    a['main_orders'][-13,:2]=1
    [v]=changes(a,b)
    assert v['names']==2 and v['session']==1765 and v['support']=='1=1 2=1'
    [other]=changes(b,a)
    assert other['delta']==pytest.approx(-.3)
    a['main_held'][:]=False
    with pytest.raises(AssertionError):
        changes(a,b)

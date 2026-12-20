"""Known entry-price differences, position sizes and missing purchases."""
import numpy as np
import pytest

from audit_intraday275 import common, compare, payment


def trade(price,units=100,slot=30):
    cost,fee = payment(price,units,2)
    proceeds,out = payment(110,units,-2)
    return dict(q=units,o=price,buy=slot,sell=224,lot=1,x=110,marks=[100,101,102,105],
                net=proceeds-out-cost-fee)


def test_entry_shift_and_smaller_size():
    a,b = trade(99,80),trade(100,50,32)
    timing,scale = common(a,b,2)
    assert timing==trade(100,50,32)['net']-trade(99,50)['net']<0
    assert scale==trade(99,50)['net']-a['net']<0


def test_new_and_missed_stock_on_either_side_of_split():
    a = {(0,1):trade(99),(0,2):trade(120)}
    b = {(0,1):trade(99),(1,1):trade(90)}
    early,late = compare(a,b,2,np.array(['2018-12-27','2019-01-03'],dtype='datetime64[D]'))
    assert early['delta']==-early['missed']==-trade(120)['net']>0
    assert early['common']==1 and early['timing']==early['scale']==0
    assert late['delta']==late['new']==trade(90)['net']>0
    assert not late['common'] and not late['skipped']


@pytest.mark.parametrize('bad',[dict(x=111),dict(sell=225),dict(lot=2),
                               dict(marks=[100,101,102,106]),dict(net=0)])
def test_different_exit_or_inconsistent_money_is_not_timing(bad):
    a=trade(100)
    with pytest.raises(ValueError):
        common(a,dict(a,**bad),2)

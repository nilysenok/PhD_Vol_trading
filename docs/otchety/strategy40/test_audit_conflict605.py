import pytest
from audit_conflict605 import orientation


def panel():
    signal=dict(keys='80',raw_AU='40',raw_AD='28',raw_AJ='20',raw_AF='27',raw_A='20',bought_A='9')
    rights=dict(keys='20',dates='20',tickers='5',status='PASS',mandatory='True')
    buys=dict(keys='9',dates='7',tickers='5',status='INSUFFICIENT',mandatory='True')
    return signal,rights,buys


def test_attrition():
    r=orientation(*panel())
    assert [r[k] for k in ('lost_final','lost_previous','not_bought','bought')]==[53,7,11,9]
    assert [r[k] for k in ('u_only','w_only','joint','neither')]==[20,8,20,32]


@pytest.mark.parametrize('i,k,v',[(0,'raw_AJ','21'),(0,'raw_AD','12'),(0,'raw_AF','19'),
                                  (1,'dates','19'),(1,'tickers','4'),(2,'status','PASS'),
                                  (2,'keys','8'),(2,'tickers','6')])
def test_bad(i,k,v):
    rows=panel()
    rows[i][k]=v
    with pytest.raises(ValueError):
        orientation(*rows)

import pytest
import pandas as pd

from audit_dates506 import verify, counts, MISSES
from audit_s506_prefix import stopped, orders, trials


def test_signed_counts():
    assert verify()=={'S5-05':172,'S6-04':172,'S6-05':172}


@pytest.mark.parametrize('bad',['yields','missing_prices',*MISSES])
def test_bad_dates(bad):
    record=dict(payouts=3,yields=3,missing_prices=0,reason_counts=dict.fromkeys(MISSES,0))
    assert counts(record)==3
    if bad in MISSES:
        record['reason_counts'][bad]+=1
    else:
        record[bad]+=1
    with pytest.raises(ValueError):
        counts(record)


def test_separate_matrix_error():
    assert len(stopped())==51


def test_generated_masks_and_dates():
    trials()


@pytest.mark.parametrize('column',['known','target','expires','due'])
def test_clock(column):
    d=pd.Timestamp('2016-01-11')
    data=pd.DataFrame([dict(ticker='IRAO',kind='DAY',night=False,
                            known=d+pd.Timedelta(hours=12),
                            target=d+pd.Timedelta(minutes=730),
                            expires=d+pd.Timedelta(minutes=730),
                            due=d+pd.Timedelta(minutes=1040))])
    assert orders(data)==[('2016-01-11','IRAO')]
    data[column]+=pd.Timedelta(minutes=10)
    with pytest.raises(ValueError,match=column):
        orders(data)

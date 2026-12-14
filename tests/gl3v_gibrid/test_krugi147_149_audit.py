from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit147',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi147_149.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def notice(day,ident,amount='10',record='2023-07-10',cancel=False,formal='NEWM',ticker='A'):
    return dict(year='2023',news_id=str(ident),ticker=ticker,isin='ISIN',publication_at_msk=day+' 12:00:00',
        known_from_date_conservative=str((pd.Timestamp(day)+pd.Timedelta(days=1)).date()),record_date=record,
        dps=amount,currency='RUB',is_ca_cancelled_by_this_notice=str(cancel),security_code='A',fraction_denominator_raw='',ca_reference='CA',formal_function=formal)


def test_versions_zero_cancel_revival_missing_and_no_future_fill():
    rows=[notice('2023-06-01',1),notice('2023-06-02',2,cancel=True),notice('2023-06-03',3),
          notice('2023-06-04',4,amount='0'),notice('2023-06-05',5,record=''),notice('2023-06-06',6,amount='20')]
    active=a.normalize(pd.DataFrame(rows))
    assert active.news_id.tolist()==['1','3','6']
    assert active.iloc[0].stop==pd.Timestamp('2023-06-03')
    assert active.iloc[1].stop==pd.Timestamp('2023-06-05')
    assert active.iloc[2].known==pd.Timestamp('2023-06-07')
    # Formal cancellation is not a CA cancellation; explicit CA flag wins.
    x=a.normalize(pd.DataFrame([notice('2023-06-01',1,formal='CANC')]))
    assert len(x)==1


def test_tied_conflict_and_overlapping_duplicates_fail():
    left=notice('2023-06-01',1);right=notice('2023-06-01',2,amount='20')
    with pytest.raises(AssertionError):a.normalize(pd.DataFrame([left,right]))
    right=notice('2023-06-02',2);right['ca_reference']='OTHER'
    with pytest.raises(AssertionError):a.normalize(pd.DataFrame([left,right]))


def test_calendar_strict_price_and_future_not_used():
    versions=a.normalize(pd.DataFrame([notice('2023-06-01',1,record='2023-06-07')]))
    rows=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2023-06-05'])})
    prices=pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2023-06-02','2023-06-05','2023-06-06']),'close':[100.,1.,1.]})
    np.testing.assert_allclose(a.addition(rows,1,versions,prices,147),[.01])
    future=a.normalize(pd.DataFrame([notice('2023-06-01',1,record='2023-06-07'),notice('2023-06-05',2,amount='50',record='2023-06-07')]))
    np.testing.assert_array_equal(a.addition(rows,1,versions,prices,147),a.addition(rows,1,future,prices,147))
    assert a.back('2023-01-05',True)==pd.Timestamp('2022-12-30')
    assert a.back('2023-01-05',False)==pd.Timestamp('2023-01-05')


def test_sum_different_actions_then_square_and_four_combinations():
    left=notice('2023-06-01',1,record='2023-06-07');right=notice('2023-06-01',2,amount='20',record='2023-06-07');right['ca_reference']='OTHER'
    versions=a.normalize(pd.DataFrame([left,right]))
    rows=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2023-06-05'])})
    prices=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2023-06-02']),'close':[100.]})
    np.testing.assert_allclose(a.addition(rows,1,versions,prices,149),[.09])
    split=notice('2023-06-01',1,ticker='VTBR',amount='.002')
    np.testing.assert_allclose(a.normalize(pd.DataFrame([split])).amount,[10.])


def test_four_calendar_combinations_average_squares_not_yields():
    versions=a.normalize(pd.DataFrame([notice('2023-04-01',1,record='2023-05-02')]))
    rows=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2023-04-28'])})
    prices=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2023-04-27']),'close':[100.]})
    np.testing.assert_allclose(a.addition(rows,1,versions,prices,147),[.01])
    np.testing.assert_allclose(a.addition(rows,1,versions,prices,148),[0.])
    np.testing.assert_allclose(a.addition(rows,1,versions,prices,149),[.0025])


def test_T1_regime_and_cancelled_only_stream_has_zero_signal():
    rows=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2023-07-31'])})
    prices=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2023-07-28']),'close':[100.]})
    versions=a.normalize(pd.DataFrame([notice('2023-07-01',1,record='2023-08-01')]))
    np.testing.assert_allclose(a.addition(rows,1,versions,prices,147),[.01])
    empty=a.normalize(pd.DataFrame([notice('2023-07-01',1,record='2023-08-01',cancel=True)]))
    np.testing.assert_array_equal(a.addition(rows,1,empty,prices,147),[0.])

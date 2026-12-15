"""Synthetic checks before A558 prefix I/O."""
import numpy as np
import pandas as pd
import pytest
import audit as a


def frame(stamps,closes):
    return pd.DataFrame(dict(timestamp=pd.to_datetime(stamps),open=np.asarray(closes,float),close=np.asarray(closes,float)))


def sample():
    return frame(['2014-06-09 10:00','2014-06-09 10:10','2014-06-09 10:20','2014-06-10 10:00','2014-06-10 10:10'],[100,110,99,198,217.8])


def test_two_days_overnight_and_lag_reset():
    q=sample();z=a.reconstruct(q)
    r=np.log(q.close.to_numpy()[1:]/q.close.to_numpy()[:-1])
    np.testing.assert_allclose(z.rv,[r[0]**2+r[1]**2,r[2]**2+r[3]**2],rtol=1e-14,atol=1e-16)
    np.testing.assert_allclose(z.bv,(np.pi/2)*np.array([abs(r[0]*r[1]),abs(r[2]*r[3])]),rtol=1e-14,atol=1e-16)
    assert z.rv.iloc[1]!=r[3]**2
    assert z.bv.iloc[1]!=(np.pi/2)*(abs(r[1]*r[2])+abs(r[2]*r[3]))
    np.testing.assert_allclose(z.continuous+z.jump,z.rv,rtol=0,atol=0)


def test_zero_and_single_return_pairs_empty():
    q=frame(['2014-06-09 10:00','2014-06-09 10:10','2014-06-10 10:00'],[100,100,100])
    z=a.reconstruct(q)
    np.testing.assert_array_equal(z[['rv','bv','jump','continuous','indicator']],0)
    q.loc[q.index[-1],"close"]=200;z=a.reconstruct(q)
    assert z.bv.iloc[1]==0 and z.jump.iloc[1]==z.rv.iloc[1] and z.indicator.iloc[1]==1


def test_first_bar_not_return_and_short_history():
    q=sample().iloc[:1]
    assert a.reconstruct(q).empty
    q=frame(['2014-06-09 10:00','2014-06-10 10:00'],[100,120])
    z=a.reconstruct(q)
    assert list(z.index)==[pd.Timestamp('2014-06-10')]
    assert z.bv.iloc[0]==0


def test_mutated_future_and_physical_prefix_exact():
    q=sample();cut=pd.Timestamp('2014-06-10')
    prefix=a.reconstruct(q[q.timestamp.lt(cut)])
    pd.testing.assert_frame_equal(a.reconstruct(q).loc[prefix.index],prefix,check_exact=True)
    changed=q.copy();changed.loc[changed.timestamp.ge(cut),'close']*=1000
    pd.testing.assert_frame_equal(a.reconstruct(changed).loc[prefix.index],prefix,check_exact=True)


def test_reject_future_before_reader(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('I/O must not occur')
    monkeypatch.setattr(a.pd,'read_parquet',forbidden)
    with pytest.raises(ValueError):a.read(a.PANEL,[], '2026-03-02','date')
    with pytest.raises(ValueError):a.read(a.PANEL,[], '2026-02-04','date')
    assert a.bound('2026-02-03')==pd.Timestamp('2026-02-04')


def test_sha_index_ignored_column_order_preserved():
    q=pd.DataFrame(dict(ticker=['A'],date=[pd.Timestamp('2014-01-01')],rv=[1.],jump=[.1],bv=[.9]))
    assert a.sha(q)==a.sha(q.set_axis([999]))
    assert a.sha(q)!=a.sha(q[['ticker','date','rv','bv','jump']])


def test_comparison_zero_indicator_keys_and_tolerance():
    q=sample();z=a.reconstruct(q);p=z[['rv','bv','jump']].copy()
    v,bad=a.compare(p,z,'2016-12-31','A')
    assert not bad and all(v[k]==0 for k in ('absent','extra','err_rv','err_jump','err_bv','err_i','err_add','zero_err'))
    wrong=p.copy();wrong.iloc[1,wrong.columns.get_loc('jump')]=0
    v,bad=a.compare(wrong,z,'2016-12-31','A');assert v['err_i']==1 and any(x[-1]=='indicator' for x in bad)
    missing=p.iloc[1:];v,bad=a.compare(missing,z,'2016-12-31','A');assert v['extra']==1
    assert not a.mismatch(np.array([1+1e-11]),np.array([1.])).any()
    assert a.mismatch(np.array([1+1e-8]),np.array([1.])).all()


def test_invalid_prices_and_duplicate_timestamps_stop():
    q=sample();q.loc[1,'close']=0
    with pytest.raises(AssertionError):a.reconstruct(q)
    q=sample();q.loc[1,'timestamp']=q.loc[0,'timestamp']
    with pytest.raises(AssertionError):a.reconstruct(q)

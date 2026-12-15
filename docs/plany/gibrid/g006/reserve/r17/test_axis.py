"""Synthetic personal-clock, readiness, and physical-source-cut tests."""
from datetime import date,timedelta
from unittest.mock import patch
import pytest
from axis import Axis,periods_before
from model import NAMES


def history(start='2014-01-01',n=480):
    first=date.fromisoformat(start)
    return [dict(ticker=name,date=(first+timedelta(days=j)).isoformat(),rv=1.+i/10)
            for i,name in enumerate(NAMES) for j in range(n)]


def test_own_axis_h22_not_hplus1():
    rows=history('2015-01-01',50)
    a=Axis(rows);r=a.label('AFLT','2015-01-01','2015-01-01','2015-04-01')
    assert r['tp']=='2015-01-23' and r['status']=='ok'
    rows=[r for r in rows if not(r['ticker']=='AFLT' and r['date']=='2015-01-02')]
    r=Axis(rows).label('AFLT','2015-01-01','2015-01-01','2015-04-01')
    assert r['tp']=='2015-01-24'


def test_zero_does_not_compress_clock():
    rows=history('2015-01-01',50)
    for r in rows:
        if r['date']=='2015-01-02':r['rv']=0.
    a=Axis(rows)
    assert a.label('AFLT','2015-01-01','2015-01-01','2015-04-01')['tp']=='2015-01-23'
    assert a.label('AFLT','2015-01-30','2015-01-01','2015-04-01')['status']=='unknown'


def test_missing_query_no_future_membership():
    a=Axis(history('2015-01-01',50))
    assert a.label('AFLT','2015-03-01','2015-01-01','2015-04-01')['status']=='no_s'
    assert a.label('AFLT','2015-01-20','2015-01-01','2015-02-01')['status']=='outside'


def test_ready_uses_last_completed_not_today():
    rows=history();a=Axis(rows)
    counts=a.prefix('2015-01-01').component_counts('2015-01-01')
    assert min(counts)>=22
    assert not a.ready('2015-01-01','2015-01-01',counts)
    assert a.ready('2015-01-03','2015-01-01',counts)
    modified=[dict(r,rv=0.) if r['date']>='2015-01-03' else r for r in rows]
    b=Axis(modified)
    assert b.ready('2015-01-03','2015-01-01',counts)==a.ready('2015-01-03','2015-01-01',counts)
    assert b.prefix('2015-01-03').ready('2015-01-03','2015-01-01',counts)


def test_unshared_last_session_and_break():
    a=Axis([r for r in history() if not(r['ticker']=='AFLT' and r['date']=='2015-01-02')])
    assert not a.geometry('2015-01-03','2015-01-01')
    b=Axis(history());assert not b.geometry('2015-01-21','2015-01-01')


def test_initializer_and_source_scope():
    a=Axis(history('2015-01-01',21));assert not a.initialized('2015-02-01')
    # 22 calendar observations include the excluded IRAO break: only21 valid.
    a=Axis(history('2015-01-01',22));assert not a.initialized('2015-02-01')
    a=Axis(history('2015-02-01',22));assert a.initialized('2015-03-01')
    with pytest.raises(ValueError):Axis([dict(ticker='AFLT',date='2026-03-02',rv=1.)])
    with pytest.raises(ValueError):Axis(history()+history())


def test_source_load_is_guarded_before_any_open():
    import reader
    reader.ALLOW_TOKEN=None
    with patch('builtins.open',side_effect=AssertionError('no historical reads')):
        with pytest.raises(PermissionError):reader.authorize(None)
        with pytest.raises(PermissionError):reader.source('E2016')
        with pytest.raises(PermissionError):reader.load_prices('E2018',{})
        with pytest.raises(PermissionError):reader.file_sha(reader.S01)


def test_import_does_not_shadow_stdlib_statistics():
    import statistics
    assert statistics.mean([1,3])==2

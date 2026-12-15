"""Synthetic personal-clock, readiness, and physical-source-cut tests."""
from datetime import date,timedelta
from unittest.mock import patch
import pytest
from composition import Axis
from calendar_axis import periods_before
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


def composition_rows():
    start=date(2014,6,1)
    return [dict(ticker=name,date=(start+timedelta(days=j)).isoformat(),rv=float(1+i/20),
                 jump=float((1+i/20)*((j+i)%7)/10))
            for i,name in enumerate(NAMES) for j in range((date(2015,5,1)-start).days)]


def test_future_J_and_readiness_replacement_equals_physical_prefix():
    rows=composition_rows();s='2015-04-15';cut='2015-04-01'
    expected=Axis([r for r in rows if r['date']<s]).state(s,cut)
    assert expected['ready_T'] and expected['d']=='2015-04-14'
    changed=[dict(r,rv=float('nan'),jump=1e200) if r['date']>=s else r for r in rows]
    assert Axis(changed).state(s,cut)==expected
    assert Axis(rows).prefix(s).state(s,cut)==expected
    assert Axis([r for r in rows if r['date']<cut]).component_counts(cut)==Axis(changed).component_counts(cut)


def test_no_backwards_search_and_bad_ready_J_is_stop():
    rows=composition_rows();s='2015-04-15';cut='2015-04-01'
    missing=[r for r in rows if not(r['ticker']==NAMES[0] and r['date']=='2015-04-14')]
    out=Axis(missing).state(s,cut)
    assert not out['ready_T'] and out['d']=='' and all(v is None for v in out['z'].values())
    bad=[dict(r,jump=None) if r['ticker']==NAMES[0] and r['date']=='2015-04-14' else r for r in rows]
    with pytest.raises(ValueError):Axis(bad).state(s,cut)


def test_future_J_replacement_propagates_to_identical_queries():
    from test_core18 import training,request
    from model import fit
    from prediction import query
    rows=composition_rows();s='2015-04-15';cut='2015-04-01'
    f=fit(training(),cut,NAMES[0],'E2016')
    changed=[dict(r,jump=float('nan'),rv=0.) if r['date']>=s else r for r in rows]
    actual=[]
    for data in (rows,changed,[r for r in rows if r['date']<s]):
        state=Axis(data).state(s,cut)
        actual.append(query(f,request(s=s,d=state['d'],ready_T=state['ready_T'],z=state['z'][NAMES[0]],z_next=state['z'][NAMES[1]])))
    assert actual[0]==actual[1]==actual[2]

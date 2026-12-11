"""Fake saved frames, isolated reader functions; no model/realparquet import."""
import ast,os
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
SOURCE=Path(os.environ.get('AUDIT44_SAVED_SOURCE','/tmp/trend44_admit/saved44.py'))
TICKERS=['AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR']
NEEDED=['date','ticker','pos','g_close','cost']


def frame():
    q=pd.DataFrame({'date':pd.to_datetime(['2015-01-05']*17),'ticker':TICKERS})
    for col in ['pos','g_close','g_next','cost','entries','scale']:q[col]=1.
    return q


def reader(monkeypatch,fixture,historical=False):
    tree=ast.parse(SOURCE.read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
    desired='_historical_path' if historical and any(n.name=='_historical_path' for n in nodes) else 'read_path'
    fn=next(n for n in nodes if n.name==desired);calls=[]
    def fake(path,**kw):
        calls.append(kw)
        assert any(c=='date' and op=='<' and pd.Timestamp(v)==pd.Timestamp('2021-12-31') for c,op,v in kw['filters'])
        return fixture[kw['columns']].copy() if 'columns' in kw else fixture.copy()
    monkeypatch.setattr(pd,'read_parquet',fake)
    env={'np':np,'pd':pd,'Path':Path,'TICKERS':TICKERS,'START':pd.Timestamp('2015-01-05'),
         'END':pd.Timestamp('2021-12-30'),'READS':[],'sha':lambda path:'synthetic_no_IO'}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(SOURCE),'exec'),env)
    return env[desired],calls


def test_historical_without_scale_accepts_exact_U6_projection(monkeypatch):
    q=frame().drop(columns='scale');before=q.copy(deep=True)
    target,calls=reader(monkeypatch,q,True)
    try:out=target(Path('/tmp/fake-history/daily.parquet'))
    except KeyError as error:raise AssertionError('historical U6 wrongly requires unrelated current44 columns') from error
    assert list(out.columns)==NEEDED
    assert calls[0].get('columns')==NEEDED
    assert 'scale' not in out
    pd.testing.assert_frame_equal(q,before)


@pytest.mark.parametrize('missing',['scale','g_next','entries'])
def test_current44_still_rejects_missing_financial_columns(monkeypatch,missing):
    target,_=reader(monkeypatch,frame().drop(columns=missing))
    with pytest.raises((ValueError,KeyError)):target(Path('/tmp/fake-current44/daily.parquet'))


def test_current44_full_schema_remains_unchanged(monkeypatch):
    q=frame();target,_=reader(monkeypatch,q)
    out=target(Path('/tmp/fake-current44/daily.parquet'))
    pd.testing.assert_frame_equal(q,out)


@pytest.mark.parametrize('missing',NEEDED)
def test_historical_required_fields_still_rejected(monkeypatch,missing):
    target,_=reader(monkeypatch,frame().drop(columns=missing),True)
    with pytest.raises((ValueError,KeyError,AttributeError)):target(Path('/tmp/fake-history/daily.parquet'))


@pytest.mark.parametrize('bad',['pos','g_close','cost'])
def test_historical_nonfinite_U6_finance_still_rejected(monkeypatch,bad):
    q=frame();q.loc[0,bad]=np.inf;target,_=reader(monkeypatch,q,True)
    with pytest.raises(ValueError):target(Path('/tmp/fake-history/daily.parquet'))

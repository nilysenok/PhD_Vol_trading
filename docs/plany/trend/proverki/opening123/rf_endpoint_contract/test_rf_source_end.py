"""Synthetic RF-source contract; isolated real functions, never real data or models."""
import ast
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

CHECKER=Path('/tmp/trend43_gate_prepare/proverka43_gate.py')
EXTRA=Path('/tmp/trend43_gate_prepare/own43_gate_extra.py')
START=pd.Timestamp('2022-01-03')
END=pd.Timestamp('2026-02-03')
SOURCE_END=pd.Timestamp('2025-12-30')


def isolated(path,names,namespace):
    tree=ast.parse(path.read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    assert not any(isinstance(n,(ast.Import,ast.ImportFrom)) for node in nodes for n in ast.walk(node))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace


@pytest.fixture
def api(tmp_path,monkeypatch):
    def forbidden(*args,**kwargs):
        raise AssertionError('RF contract test attempted market/macro I/O')
    monkeypatch.setattr(pd,'read_parquet',forbidden)
    namespace={'ROOT':tmp_path,'START':START,'END':END,'np':np,'pd':pd,'csv':csv,
               'D':SimpleNamespace(read_rate=forbidden),
               'signal_macro':pd.Series(.99,index=pd.DatetimeIndex([START,END]))}
    isolated(CHECKER,{'authorize','load_dissertation_rate'},namespace)
    return tmp_path,namespace


def source(root,rows):
    path=root/'docs/plany/trend/a_itog/stavka_dissertacii.csv'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow(('date','stavka_annual'))
        writer.writerows(rows)
    return path


VALID=[('2022-01-03',.085),('2025-12-30',.21)]


def test_validated_source_end_is_accepted_and_old_evaluator_carries_report_rf(api):
    root,namespace=api
    source(root,VALID)
    rate=namespace['load_dissertation_rate'](True)
    assert rate.index.min()==START and rate.index.max()==SOURCE_END
    dates=[START,SOURCE_END,pd.Timestamp('2026-01-05'),END]
    frame=pd.DataFrame([{'date':day,'ticker':f'T{j:02}',
                         'pos':.25,'g_close':.001*(i-1),'g_next':.001*(i-1),
                         'cost':0.,'entries':0.,'scale':17/3}
                        for j in range(17) for i,day in enumerate(dates)])
    aggregate={'START':START,'END':END,'YEARS':4+34/365,'np':np,'pd':pd,
               'TARGET':{'S3':(.62,16.4,-34.9,51.6),'S4':(.92,14.8,-28.,52.2)}}
    isolated(EXTRA,{'evaluate','shortfalls'},aggregate)
    got=aggregate['evaluate'](frame,rate,'S4')
    assert got['rate_source_last']=='2025-12-30'
    assert got['rate_at_first']==.085 and got['rate_at_last']==.21
    assert got['rate_sessions_missing_before_fill']==2
    assert got['rate_at_last']!=namespace['signal_macro'].iloc[-1]


@pytest.mark.parametrize('bad_rows',[
    [('2022-01-03',.085),('2025-12-30','nan')],
    [*VALID,('2025-12-30',.21)],
    [*VALID,('not-a-date',.21)],
    [('2022-01-03',.085),('2024-12-30',.21)],
    [('2022-01-04',.085),('2025-12-30',.21)],
],ids=['nan_source','duplicate_source','malformed_source','premature_2024_end','late_start'])
def test_existing_bad_source_guards_remain_strict(api,bad_rows):
    root,namespace=api
    source(root,bad_rows)
    with pytest.raises(ValueError):
        namespace['load_dissertation_rate'](True)


def test_missing_source_rows_rejected(api):
    root,namespace=api
    source(root,[])
    with pytest.raises(ValueError):namespace['load_dissertation_rate'](True)


def test_authorization_remains_before_fake_source_io(api):
    _,namespace=api
    with pytest.raises(PermissionError):namespace['load_dissertation_rate'](False)

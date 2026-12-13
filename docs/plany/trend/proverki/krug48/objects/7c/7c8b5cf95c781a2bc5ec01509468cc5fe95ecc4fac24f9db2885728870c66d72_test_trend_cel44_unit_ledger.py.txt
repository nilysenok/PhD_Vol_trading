"""Append-only scientific receipts and whole-run refusal, GREEN HOLD."""
import hashlib
import json
from datetime import datetime,timedelta
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import pytest
from unit_fixture44 import SOURCE,synthetic_market
import cel_unit44 as U
import cel_grid44 as G
import cel_run44 as RUN


def manifest_files(tmp):
    code=tmp/'known_source.py';data=tmp/'known_input.csv'
    code.write_text('synthetic_source = 1\n')
    data.write_text('date,close\n2014-12-18,0.0071\n2015-01-20,0.79\n')
    paths=[]
    for label,file in [('source',code),('input',data)]:
        path=tmp/(label+'_manifest.json')
        path.write_text(json.dumps({'scope':'unit-test-synthetic',
            'files':[{'path':str(file),'sha256':hashlib.sha256(file.read_bytes()).hexdigest()}]}))
        paths.append(path)
    return tuple(paths)


def records(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_ledger_append_UTC_hashes_and_union_not_event_count(tmp_path):
    source,inputs=manifest_files(tmp_path);path=tmp_path/'attempts.jsonl'
    names=[p.name for p in G.krug44()]
    ledger=RUN.AttemptLedger44(path,'known44',source,inputs)
    ledger.started(names[0]);prefix=path.read_bytes()
    ledger.completed(names[0]);ledger.started(names[12]);ledger.blocked_unit(names[12],'unit test blocked')
    assert path.read_bytes().startswith(prefix) and path.read_bytes().endswith(b'\n')
    rows=records(path)
    assert [r['status'] for r in rows]==['started','completed','started','blocked_unit']
    required={'time_utc','run_id','point_name','mode','sourceSHA','inputSHA','status','reason'}
    for r in rows:
        assert required<=set(r)
        assert r['run_id']=='known44'
        assert r['mode']=='razrabotka_full17_close_next'
        assert r['sourceSHA']==hashlib.sha256(source.read_bytes()).hexdigest()
        assert r['inputSHA']==hashlib.sha256(inputs.read_bytes()).hexdigest()
        stamp=datetime.fromisoformat(r['time_utc'].replace('Z','+00:00'))
        assert stamp.utcoffset()==timedelta(0)
    assert rows[-1]['reason']=='unit test blocked'
    assert RUN.attempted_names44(path)=={names[0],names[12]}
    assert RUN.attempt_count44(path)==2
    assert RUN.attempt_count44(path,registry_names=[names[0],names[1],names[12]])==3
    assert names[2] not in RUN.attempted_names44(path)


def test_no_ledger_context_refuses_before_new_full17(monkeypatch):
    calls=[]
    def no_calculation(*a,**kw):
        calls.append(True)
        raise AssertionError('engine reached without frozen attempt context')
    monkeypatch.setattr(RUN.R13,'wides13',no_calculation)
    with pytest.raises((ValueError,RuntimeError,PermissionError)):
        RUN.run_krug44(object(),None,pd.DataFrame(),51.882352941176464,ledger=None)
    assert calls==[]


def test_actual_unit_failure_starts_receipt_then_blocks_and_stops_grid(tmp_path,monkeypatch):
    path=tmp_path/'attempts.jsonl'
    mk=synthetic_market()
    bundle=SimpleNamespace(mode='razrabotka',mk=mk,svod=pd.DataFrame({'known':[1.]}))
    ledger=RUN.development_ledger44(bundle,mk.rate,path,'blocked44')
    first=G.krug44()[0].name;calls=[]
    def model(bundle,pt):
        if pt.name==G.CONTROL:
            return object(),object()  # Explicit control receipt is not a new trial.
        rows=records(path)
        assert rows[-1]['point_name']==pt.name and rows[-1]['status']=='started'
        calls.append(pt.name)
        raise U.UnitPricingError('known synthetic unpriceable leg')
    monkeypatch.setattr(RUN.R13,'wides13',model)
    with pytest.raises(U.UnitPricingError):
        RUN.run_krug44(bundle,mk.rate,pd.DataFrame(),51.882352941176464,ledger=ledger)
    assert calls==[first]
    rows=records(path)
    assert [r['status'] for r in rows]==['started','blocked_unit']
    assert all(r['point_name']==first for r in rows)
    assert rows[-1]['reason'] and RUN.attempt_count44(path)==1
    assert set(G.krug44()[i].name for i in range(1,24)).isdisjoint(RUN.attempted_names44(path))

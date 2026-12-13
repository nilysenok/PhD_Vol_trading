"""Fault-injection public endpoints, retaining real ledger/native/saved validators."""
import copy,json
import numpy as np
import pandas as pd
import pytest
from .fixtures_runtime49 import bundle49,wide49,bind_writers,real_unit_refusal


def run_context(api,tmp_path,monkeypatch,run_id):
    cel=bind_writers(api,tmp_path/'cel',monkeypatch);bundle,rate=bundle49(api,n=260)
    api['R'].save_series(cel/api['G'].CONTROL/'daily.parquet',wide49(api),wide49(api))
    ledger=api['RUN'].development_ledger49(bundle,rate,path=cel/'attempts49.jsonl',run_id=run_id)
    previous=pd.DataFrame(columns=api['R9'].COLS9)
    return cel,bundle,rate,ledger,previous


@pytest.mark.parametrize('which',[0,1])
@pytest.mark.parametrize('field',['P','G','C','Ct','E'])
@pytest.mark.parametrize('bad',[np.nan,np.inf])
def test_required_financial_output_aborts_before_eval_sink_completed(api,tmp_path,monkeypatch,which,field,bad):
    cel,bundle,rate,ledger,previous=run_context(api,tmp_path,monkeypatch,'bad_output')
    pair=[wide49(api),wide49(api)];getattr(pair[which],field)[2,0]=bad;calls=[]
    names={p.name for p in api['G'].krug49()}
    monkeypatch.setattr(api['R13'],'wides13',lambda bundle,pt,*a,**kw:tuple(pair) if pt.name in names else (wide49(api),wide49(api)))
    original=api['RUN'].evaluate_pair49
    def evaluate(*a,**kw):calls.append('eval');return original(*a,**kw)
    monkeypatch.setattr(api['RUN'],'evaluate_pair49',evaluate)
    with pytest.raises(ValueError):
        api['RUN'].run_krug49(bundle,rate,previous,0.,log=lambda *x:None,ledger=ledger,
            series_sink=lambda *a:calls.append('sink'))
    assert calls==[]
    events=[json.loads(line) for line in ledger.path.read_text().splitlines()]
    assert len(events)==1 and events[0]['status']=='started'
    assert not (cel/'outcomes49.json').exists() and not (cel/'terminal_census49.json').exists()
    assert not any((cel/p.name/'daily.parquet').exists() for p in api['G'].krug49())


@pytest.mark.parametrize('field,value',[('M',np.zeros((12,17))),('E',None),('scale',0.),('scale',17/6),('scale',np.inf),
    ('dates',np.repeat(np.datetime64('2017-01-03'),12)),('dates',np.arange('2022-01-03','2022-01-15',dtype='datetime64[D]'))])
def test_required_native_shape_clock_scale_strict(api,field,value):
    a,b=wide49(api),wide49(api);setattr(a,field,value)
    with pytest.raises(ValueError):api['RUN'].validate_native49(a,b)


def test_generic_unit_pricing_error_is_abort_not_blocked(api,tmp_path,monkeypatch):
    cel,bundle,rate,ledger,previous=run_context(api,tmp_path,monkeypatch,'generic_error')
    def fail(bundle,pt,*a,**kw):
        if pt.name not in {p.name for p in api['G'].krug49()}:return wide49(api),wide49(api)
        raise api['U'].UnitPricingError('generic error without verified needed proof')
    monkeypatch.setattr(api['R13'],'wides13',fail)
    with pytest.raises(api['U'].UnitPricingError):api['RUN'].run_krug49(bundle,rate,previous,0.,ledger=ledger,log=lambda *a:None,series_sink=lambda *a:None)
    assert [json.loads(x)['status'] for x in ledger.path.read_text().splitlines()]==['started']
    assert not (cel/'outcomes49.json').exists()


def test_recognized_actual_unit_proof_allblocked_no_financial_saves(api,tmp_path,monkeypatch):
    cel,bundle,rate,ledger,previous=run_context(api,tmp_path,monkeypatch,'needed_unit')
    record=real_unit_refusal(api);calls=[]
    def refusal(bundle,pt,*a,**kw):
        if pt.name not in {p.name for p in api['G'].krug49()}:return wide49(api),wide49(api)
        raise api['A48'].UnitRefusal48(record['code'],copy.deepcopy(record['evidence']))
    monkeypatch.setattr(api['R13'],'wides13',refusal)
    frame,stats,selection=api['RUN'].run_krug49(bundle,rate,previous,0.,ledger=ledger,log=lambda *a:None,
        series_sink=lambda *a:calls.append('sink'))
    assert len(frame)==len(selection)==0 and stats=={} and calls==[]
    events=[json.loads(x) for x in ledger.path.read_text().splitlines()]
    assert len(events)==16 and sum(e['status']=='blocked_unit' for e in events)==8
    status=json.loads((cel/'outcomes49.json').read_text());assert status['completed_points']==0
    path=cel/'selection49.csv';selection.to_csv(path,index=False)
    typed=api['PICK'].load_selection49(path,outcomes=status)
    assert typed.eligible.dtype.kind=='b' and api['PICK'].select49(typed)[0]=={}


def test_unused_raw_cash_quote_not_universal_ban_when_actual_exposure_zero(api):
    # The source reduction domain is separate from required financial output integrity.
    a,b=wide49(api),wide49(api);api['RUN'].validate_native49(a,b)
    b.G[0,0]=np.nan
    with pytest.raises(ValueError):api['RUN'].validate_native49(a,b)

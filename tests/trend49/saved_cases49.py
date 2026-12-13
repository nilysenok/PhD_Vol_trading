"""Physical fresh8 ledger, strict saved schema and call-time namespace."""
import copy,json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from .fixtures_runtime49 import physical8,selection_schema,wide49


@pytest.mark.parametrize('blocked',[(),(0,),(4,),tuple(range(8))])
def test_fresh8_physical_lineage_no_fabricated_rows_and_full_family(api,tmp_path,monkeypatch,blocked):
    _,_,ledger,status=physical8(api,tmp_path/'cel',monkeypatch,blocked=blocked)
    names=[p.name for p in api['G'].krug49()]
    actual=[n for i,n in enumerate(names) if i not in blocked]
    assert status['version']=='declared8-partial-family49-v1'
    assert status['declared8']==status['started8']==8
    assert status['completed_points']==status['valid_rows']==len(actual)
    assert status['completed_names']==actual
    events=[json.loads(line) for line in ledger.path.read_text().splitlines()]
    assert len(events)==16 and sum(e['status']=='started' for e in events)==8
    assert [e['point_name'] for e in events if e['status']=='completed']==actual
    assert [e['point_name'] for e in events if e['status']=='blocked_unit']==[names[i] for i in blocked]
    assert all((tmp_path/'cel'/n/'daily.parquet').exists()==(n in actual) for n in names)
    api['RUN'].validate_outcomes49(status,actual)
    api['RUN'].validate_saved_outcomes49(status,actual)
    assert status['family_eligibility']['G49A']['status']==('complete' if not blocked else 'UNKNOWN/unit-incomplete')
    frame=selection_schema(api,status);path=tmp_path/'cel'/'selection49.csv';frame.to_csv(path,index=False)
    got=api['PICK'].load_selection49(path,outcomes=status)
    assert got.name.tolist()==actual and got.eligible.dtype.kind=='b'
    named,none,dropped=api['PICK'].select49(got)
    assert named=={} and 'G49A' in none
    if blocked and len(got):
        assert np.isnan(got.K_orig_k.to_numpy(float)).all()
        assert np.isnan(got.K_k.to_numpy(float)).all()


@pytest.mark.parametrize('forbidden',[True,False,None])
def test_physical_census_any_completed_key_rejected_at_saved_loader(api,tmp_path,monkeypatch,forbidden):
    _,_,_,status=physical8(api,tmp_path/'cel',monkeypatch,blocked=(0,))
    path=tmp_path/'cel'/'selection49.csv';selection_schema(api,status).to_csv(path,index=False)
    baseline=api['PICK'].load_selection49(path,outcomes=status);assert len(baseline)==7
    cp=tmp_path/'cel'/'terminal_census49.json';bad=json.loads(cp.read_text());bad['completed']=forbidden;cp.write_text(json.dumps(bad))
    with pytest.raises(ValueError):api['PICK'].load_selection49(path,outcomes=status)


@pytest.mark.parametrize('mutation',['sha','started','completed','bool','zero_proof'])
def test_outcome_mutants_reach_real_physical_validator(api,tmp_path,monkeypatch,mutation):
    _,_,ledger,status=physical8(api,tmp_path/'cel',monkeypatch,blocked=(0,));bad=copy.deepcopy(status)
    if mutation=='sha':bad['ledger_sha256']='0'*64
    elif mutation=='started':bad['started8']=7
    elif mutation=='completed':bad['completed_names']=bad['completed_names'][:-1]
    elif mutation=='bool':bad['completed']=float('nan')
    else:bad['blocked_points'][0]['refusal']['evidence']['issues'][0]['exposure']=0.
    with pytest.raises((ValueError,TypeError,KeyError)):
        api['RUN'].validate_outcomes49(bad,status['completed_names'],ledger_path=ledger.path)


def test_partial_K_needs_physical_census_and_keeps_all8_graph(api,tmp_path,monkeypatch):
    _,_,_,status=physical8(api,tmp_path/'cel',monkeypatch,blocked=(4,))
    vals={n:1. for n in status['completed_names']};edges={n:api['G'].neighbours_names(n) for n in vals}
    got=api['RUN'].k_values49(vals,edges)
    assert set(got)==set(vals) and all(np.isnan(v) for v in got.values())
    (tmp_path/'cel'/'terminal_census49.json').unlink()
    with pytest.raises((ValueError,FileNotFoundError)):api['RUN'].k_values49(vals,edges)


@pytest.mark.parametrize('column,value',[('eligible','1'),('admitted','nan'),('orig_goals_met',''),('wr_orig','NaN'),('K_orig_k','')])
def test_saved_bool_finite_and_complete_K_strict(api,tmp_path,monkeypatch,column,value):
    _,_,_,status=physical8(api,tmp_path/'cel',monkeypatch)
    path=tmp_path/'cel'/'selection49.csv';selection_schema(api,status).to_csv(path,index=False)
    api['PICK'].load_selection49(path,outcomes=status)
    frame=pd.read_csv(path,keep_default_na=False,dtype=str);frame.loc[0,column]=value;frame.to_csv(path,index=False)
    with pytest.raises((ValueError,TypeError)):api['PICK'].load_selection49(path,outcomes=status)


def test_empty_header_does_not_hide_completed_rows(api,tmp_path,monkeypatch):
    _,_,_,status=physical8(api,tmp_path/'cel',monkeypatch)
    path=tmp_path/'cel'/'selection49.csv';selection_schema(api,status).iloc[:0].to_csv(path,index=False)
    with pytest.raises(ValueError):api['PICK'].load_selection49(path,outcomes=status)


def test_actual_CMD_uses_active_CEL_without_manual_reader_global_rebind(api,tmp_path,monkeypatch):
    old_constants={k:getattr(api['RUN'],k) for k in ('OUTCOMES49','CENSUS49','VOL49','SELECTION49')}
    for i in range(2):
        cel=tmp_path/str(i)/'cel';_,_,_,status=physical8(api,cel,monkeypatch,run_id='context'+str(i))
        for k,v in old_constants.items():monkeypatch.setattr(api['RUN'],k,v)
        frame=pd.DataFrame({'name':status['completed_names']})
        actual=api['CMD']._outcomes(frame)
        assert actual==status
        ns=api['RUN'].saved_paths49();assert ns['CEL']==cel and ns['CENSUS49']==cel/'terminal_census49.json'
        assert {k:getattr(api['RUN'],k) for k in old_constants}==old_constants


def test_foreign_mixed_namespace_rejected_before_io(api,tmp_path,monkeypatch):
    cel=tmp_path/'cel';cel.mkdir();monkeypatch.setattr(api['R'],'CEL',cel)
    bad=api['RUN'].saved_paths49();bad['CENSUS49']=tmp_path/'foreign'/'terminal_census49.json'
    with pytest.raises(ValueError):api['RUN'].validate_saved_paths49(bad)
    with pytest.raises(ValueError):api['PICK'].load_selection49(cel/'does_not_exist.csv',saved_paths=bad)


def test_input_state_binds_actual_H1_membership_and_clock_descriptor(api,tmp_path,monkeypatch):
    bundle,rate,ledger,_=physical8(api,tmp_path/'cel',monkeypatch)
    state=api['RUN'].input_state49(bundle,rate)
    assert state['teacher_clock49']=='legacy-ownH4-source-bar-close-last-actual-H1-v1'
    for context in ('raw','dv'):
        mk=bundle.mk if context=='raw' else bundle.market(context)
        for t in api['D'].TICKERS:
            j=api['S'].constituents49(mk.bars['H1'][t].day,mk.bars['H4'][t].day)
            assert state['teacher_membership49'][context][t]==j.tolist()
    bundle.mk.bars['H1']['AFLT'].c[4]*=1.01
    with pytest.raises(ValueError):ledger.assert_inputs(bundle,rate)

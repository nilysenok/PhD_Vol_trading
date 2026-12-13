"""Postdata recovery protocol tests; real public validators, inert toy proofs.
Never a genuine fullcopy substitute. Current195pack/engineeringFIRST immutable.
"""
from copy import deepcopy
import json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from adapter_recovery48 import module,recovery_source_frozen,make_case,execute_case,sha,write_json,reference_cases as cases


def outcome(case):return json.loads((case.out/'outcomes48.json').read_text())
def event_rows(case):return [json.loads(x) for x in case.ledger.path.read_text().splitlines()]


def test_physical_plan_positive_real_validator_and_no_model(tmp_path,monkeypatch):
    c=make_case(tmp_path,monkeypatch)
    got=c.RES.validate_plan48(c.plan)
    assert got['version']=='recovery48-plan-v1'
    assert not c.ledger.path.exists() or c.ledger.path.read_bytes()==b''
    assert sha(c.old_ledger)==c.old_ledger_sha


def test_actual_resume8reuse16real49events25starts24distinct(tmp_path,monkeypatch):
    c=make_case(tmp_path,monkeypatch);df,stats,selection=execute_case(c,monkeypatch)
    out=outcome(c);rows=event_rows(c)
    assert c.models==c.names[8:] and c.sinks==c.names[8:]
    assert c.finished==c.names and len(df)==len(stats)==len(selection)==24
    assert len(rows)==32 and [r['status'] for r in rows]==['started','completed']*16
    assert [r['point_name'] for r in rows[::2]]==c.names[8:]
    assert len(c.old_ledger.read_text().splitlines())+len(rows)==49
    assert sha(c.old_ledger)==c.old_ledger_sha
    assert out['version']=='composite-recovery48-v1' and out['actual_started_events']==25
    assert out['distinct_started_names']==c.names and out['completed_names']==c.names
    assert out['original_failed_attempts'][0]['name']==c.names[8]
    assert c.RES.validate_composite48(out,c.names)==out
    census=json.loads((c.out/'terminal_census48.json').read_text());assert 'completed' not in census
    assert all(sha(r['target'])==r['sha256'] for r in c.copy_rows)


@pytest.mark.parametrize('bad',['byte','escape','alias','input','dependency','repair9'])
def test_real_plan_mutants_fail_before_model_or_new_start(tmp_path,monkeypatch,bad):
    c=make_case(tmp_path,monkeypatch);p=json.loads(c.plan.read_text())
    if bad=='byte':Path(p['reused_native'][c.names[0]]['path']).write_bytes(b'changed')
    elif bad=='escape':p['reused_native'][c.names[0]]['path']=str(c.old/c.names[0]/'daily.parquet')
    elif bad=='alias':p['aliases'][next(iter(p['aliases']))]=str(c.old_ledger)
    elif bad=='input':
        ref=p['current']['input_manifest'];v=json.loads(Path(ref['path']).read_text());v['market_state_sha256']='f'*64
        p['current']['input_manifest']=write_json(ref['path'],v)
    elif bad=='dependency':
        ref=p['current']['source_manifest'];v=json.loads(Path(ref['path']).read_text());f=next(k for k in v['files'] if k.endswith('/cel_grid48.py'))
        Path(f).write_text('# changed routing\nVALUE=2\n');v['files'][f]=sha(f);p['current']['source_manifest']=write_json(ref['path'],v)
        rf=p['current']['source_files'];ff=json.loads(Path(rf['path']).read_text())
        for row in ff['rows']:
            if Path(row['path']).name=='cel_grid48.py':row['after']=sha(f)
        p['current']['source_files']=write_json(rf['path'],ff)
    else:
        sealref=p['original']['seal'];seal=json.loads(Path(sealref['path']).read_text());oldrows=[json.loads(x) for x in c.old_ledger.read_text().splitlines()]
        oldrows.append({**oldrows[-1],'status':'completed'})
        c.old_ledger.write_text('\n'.join(json.dumps(x) for x in oldrows)+'\n');seal['ledger_sha256']=sha(c.old_ledger)
        p['original']['seal']=write_json(sealref['path'],seal)
    write_json(c.plan,p)
    with pytest.raises((ValueError,TypeError,KeyError,FileNotFoundError)):c.RES.validate_plan48(c.plan)
    assert not c.ledger.path.exists() or c.ledger.path.read_bytes()==b''


@pytest.mark.parametrize('fault',['model_ordinary','model_generic_unit','sink_ordinary','sink_typed'])
def test_unrelated_or_sink_fault_aborts_not_fake_unitblocked(tmp_path,monkeypatch,fault):
    c=make_case(tmp_path,monkeypatch)
    with pytest.raises((ValueError,RuntimeError)):execute_case(c,monkeypatch,fault=fault)
    assert c.models==[c.names[8]]
    rows=event_rows(c);assert [r['status'] for r in rows]==['started']
    assert sha(c.old_ledger)==c.old_ledger_sha
    assert not (c.out/'outcomes48.json').exists()
    assert all(sha(r['target'])==r['sha256'] for r in c.copy_rows)


def test_recognized_model_refusal_partial_family_unknown_not_fabricated24(tmp_path,monkeypatch):
    c=make_case(tmp_path,monkeypatch);df,stats,selection=execute_case(c,monkeypatch,blocked=True)
    out=outcome(c);names=c.names[:8]+c.names[9:]
    assert len(df)==len(stats)==len(selection)==23 and out['completed_names']==names
    assert c.models==c.names[8:] and c.sinks==c.names[9:]
    assert out['actual_started_events']==25 and len(event_rows(c))==32
    assert out['family_eligibility']['G48C']['status']=='UNKNOWN/unit-incomplete'
    assert not (c.out/c.names[8]/'daily.parquet').exists()
    for key in ('K','K_t','K_k'):
        assert df.loc[df.fam.str.rstrip('0')=='G48C',key].isna().all()
    assert c.RES.validate_composite48(out,names)==out


@pytest.mark.parametrize('field,value',[('G',np.nan),('G',np.inf),('scale',1.)])
def test_reused_loaded_native_finite_scale_before_eval_model(tmp_path,monkeypatch,field,value):
    c=make_case(tmp_path,monkeypatch);load=c.RUN.R.load_series
    def malformed(path):
        wc,wn=load(path)
        if Path(path).parent.name==c.names[0]:
            wc=deepcopy(wc)
            if field=='scale':wc.scale=value
            else:getattr(wc,field)[0,0]=value
        return wc,wn
    monkeypatch.setattr(c.RUN.R,'load_series',malformed)
    with pytest.raises(ValueError):execute_case(c,monkeypatch)
    assert c.models==[] and c.finished==[]
    assert not c.ledger.path.exists() or c.ledger.path.read_bytes()==b''


@pytest.mark.parametrize('bad',['counter24','erase_failed','origin','uniform_source','native_sha','census_completed'])
def test_actual_composite_mutants_rejected(tmp_path,monkeypatch,bad):
    c=make_case(tmp_path,monkeypatch);_,_,selection=execute_case(c,monkeypatch);out=deepcopy(outcome(c))
    if bad=='counter24':out['actual_started_events']=24
    elif bad=='erase_failed':out['original_failed_attempts']=[]
    elif bad=='origin':out['native_proof'][c.names[0]]['origin']='resumed'
    elif bad=='uniform_source':out['sourceSHA']='f'*64
    elif bad=='native_sha':out['native_proof'][c.names[0]]['sha256']='f'*64
    else:
        # CENSUS disk is a saved-stage input, not a precommit outcome input.
        saved_path=c.out/'selection_saved.csv';selection.to_csv(saved_path,index=False)
        PICK=module('cel_select48');valid=PICK.load_selection48(saved_path,outcomes=out)
        assert len(valid)==len(selection)==24
        p=c.out/'terminal_census48.json';v=json.loads(p.read_text());v['completed']=False;write_json(p,v)
    with pytest.raises((ValueError,TypeError,KeyError)):
        if bad=='census_completed':PICK.load_selection48(saved_path,outcomes=out)
        else:c.RES.validate_composite48(out,c.names)


@pytest.mark.parametrize('escape',[False,True])
def test_recorded_logical_native_explicit_alias_exact_contained_target(tmp_path,monkeypatch,escape):
    c=make_case(tmp_path,monkeypatch);execute_case(c,monkeypatch);out=deepcopy(outcome(c))
    logical=str(tmp_path/'recorded_logical'/c.names[0]/'daily.parquet')
    target=c.out/c.names[0]/'daily.parquet';alias=target
    if escape:
        foreign=tmp_path/'foreign_samebytes.parquet';shutil.copyfile(target,foreign)
        target.unlink();target.symlink_to(foreign);alias=target
    out['native_proof'][c.names[0]]['path']=logical;out['proof_aliases'][logical]=str(alias)
    if escape:
        with pytest.raises(ValueError):c.RES.validate_composite48(out,c.names)
    else:assert c.RES.validate_composite48(out,c.names)==out


def test_valid_cropped_reference_matches_full_calendar_evaluation(tmp_path,monkeypatch):
    RUN,G,bundle,rate,wc,wn,ref,cropped,_=cases(tmp_path,monkeypatch)
    full=RUN.evaluate_pair48(bundle,rate,G.krug48()[8],wc,wn,ref,num=9)
    got=RUN.evaluate_pair48(bundle,rate,G.krug48()[8],wc,wn,cropped,num=9)
    pd.testing.assert_series_equal(pd.Series(got[0]),pd.Series(full[0]),check_exact=True)
    assert got[1:]==full[1:]


def test_missing_required_reference_date_is_ordinary_error(tmp_path,monkeypatch):
    RUN,G,bundle,rate,wc,wn,_,_,missing=cases(tmp_path,monkeypatch)
    with pytest.raises(ValueError):RUN.evaluate_pair48(bundle,rate,G.krug48()[8],wc,wn,missing,num=9)


def test_whole_composite_after_ROOT5_install_with_exact_nonrecursive_aliases(tmp_path,monkeypatch):
    c=make_case(tmp_path,monkeypatch);plan=json.loads(c.plan.read_text())
    saved_before={};before_dir=tmp_path/'old_ROOT5_before';before_dir.mkdir()
    five=('cel_bd.py','cel_cmdlate.py','cel_sel25.py','cel_vorota.py','cel_wrt.py')
    for name in five:
        logical=c.installed/name;snapshot=before_dir/name;shutil.copyfile(logical,snapshot)
        saved_before[str(logical)]=sha(snapshot);plan['aliases'][str(logical)]=str(snapshot)
    source_files=json.loads(Path(plan['current']['source_files']['path']).read_text())
    for row in source_files['rows']:
        source=Path(row['source']);target=c.installed/source.name
        shutil.copyfile(source,target)
        # ONE hop only: target may itself be a logical oldROOT5 alias key.
        plan['aliases'][str(source)]=str(target)
    assert all(sha(c.installed/name)!=saved_before[str(c.installed/name)] for name in five)
    write_json(c.plan,plan)
    c.RES.validate_plan48(c.plan)
    execute_case(c,monkeypatch);out=outcome(c)
    assert c.RES.validate_composite48(out,c.names)==out
    assert c.models==c.names[8:] and c.sinks==c.names[8:]
    assert sha(c.old_ledger)==c.old_ledger_sha
    assert all(sha(Path(plan['aliases'][logical]))==h for logical,h in saved_before.items())


def test_ROOT5_install_without_before_alias_cannot_silently_rebase_old_proof(tmp_path,monkeypatch):
    c=make_case(tmp_path,monkeypatch);plan=json.loads(c.plan.read_text())
    rows=json.loads(Path(plan['current']['source_files']['path']).read_text())['rows']
    for row in rows:
        source=Path(row['source']);shutil.copyfile(source,c.installed/source.name)
    with pytest.raises(ValueError):c.RES.validate_plan48(c.plan)

"""Required after genuine development48 integration; never auto-skip/fullcopy fallback."""
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from adapter48 import ROOT,module,source_frozen
from adapter_recovery48 import portable_composite48,recovery_source_frozen


def synthetic_bundle(mk,mode):
    DIV=module('cel_div');R9=module('cel_run9')
    svod=pd.DataFrame([('AFLT',pd.Timestamp('2023-05-10'),8.,
        pd.Timestamp('2023-04-01'),1,1)],columns=DIV.COLS)
    return R9.Bundle(mk,mode,svod=svod)


def test_original17_zero_inactive_not_active_only():
    M=module('cel_metr');PICK=module('cel_select48')
    dates=np.datetime64('2020-01-01')+np.arange(40).astype('timedelta64[D]')
    pos=np.ones((40,17));pos[:,-1]=0
    gross=np.tile(np.r_[np.full(22,.01),np.full(18,-.01)][:,None],(1,17));gross[:,-1]=0
    zero=np.zeros_like(pos)
    w=M.Wide(dates,pos,gross,zero,zero,zero,np.ones_like(pos,bool))
    assert PICK.orig_share(w,np.ones(40,bool))==pytest.approx(55*16/17,abs=1e-12,rel=0)


def test_control_floor_and_C02_comparison_remain_separate(tmp_path,monkeypatch):
    G=module('cel_grid48');C=module('cel_cmd48');R=module('cel_run');PICK=module('cel_select48')
    monkeypatch.setattr(R,'CEL',tmp_path)
    old=tmp_path/G.S4X/'daily.parquet';new=tmp_path/G.CONTROL/'daily.parquet'
    for p in (old,new):p.parent.mkdir(parents=True);p.write_bytes(p.parent.name.encode())
    values={G.S4X:51.882352941176484,G.CONTROL:52.57058823529411}
    dates=np.array(['2020-01-01'],dtype='datetime64[D]')
    monkeypatch.setattr(R,'load_series',lambda path:(type('SyntheticWide',(),{'dates':dates,'marker':Path(path).parent.name})(),None))
    monkeypatch.setattr(PICK,'orig_share',lambda w,mask:values[w.marker])
    result=C.measure_control(old)
    assert result['wr_orig']==values[G.S4X] and result['comparison_wr_orig']==values[G.CONTROL]
    assert result['sha256']==hashlib.sha256(old.read_bytes()).hexdigest()
    assert result['comparison_sha256']==hashlib.sha256(new.read_bytes()).hexdigest()


def test_fullcopy_open_svod_itog_and_check_without_ROOTwrites(tmp_path_factory,monkeypatch,capsys):
    # No fake development namespace: run only after real dev48 rows are installed.
    G=module('cel_grid48');R=module('cel_run');V=module('cel_vorota');CEL=module('cel')
    SV=module('cel_svod');IT3=module('cel_itog3');IT=module('cel_itog');IT2=module('cel_itog2')
    from test_trend_cel14 import copy_dir
    from test_trend_cel12 import open_kw
    from trend_gate_fixture3839 import integration_gate_market,actual_performance_rate
    source_cel=R.CEL;RUN=module('cel_run48')
    origin=json.loads((source_cel/'outcomes48.json').read_text())
    version=origin.get('version')
    if version=='declared24-partial-family48-v1':
        RUN.validate_outcomes48(origin,origin['completed_names'],ledger_path=source_cel/'attempts48.jsonl')
    elif version=='composite-recovery48-v1':
        RUN.validate_saved_outcomes48(origin,origin['completed_names'])
    else:raise ValueError('genuine48 requires authentic native or composite metadata')
    protect=[R.REESTR,V.VOROTA,ROOT/'docs/plany/trend/CEL_SVOD.md',ROOT/'docs/plany/trend/CEL_ITOG3.md',
             source_cel/'outcomes48.json',source_cel/'terminal_census48.json']
    protect += [source_cel/name for name in ('attempts48.jsonl','attempts48_resumed.jsonl') if (source_cel/name).is_file()]
    before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in protect}
    tmp=tmp_path_factory.mktemp('cel48integration');copy_dir(R.CEL,tmp)
    if version=='declared24-partial-family48-v1':
        # Preserve the original native48 proof path and its assertions.
        for name in ('attempts48.jsonl','outcomes48.json','terminal_census48.json'):
            shutil.copy2(source_cel/name,tmp/name)
            assert hashlib.sha256((tmp/name).read_bytes()).digest()==hashlib.sha256((R.CEL/name).read_bytes()).digest()
        manifests=tmp/'attempt48_manifests'
        assert manifests.is_symlink();manifests.unlink()
        shutil.copytree(source_cel/'attempt48_manifests',manifests)
        assert {p.name:hashlib.sha256(p.read_bytes()).digest() for p in manifests.iterdir()}=={
            p.name:hashlib.sha256(p.read_bytes()).digest() for p in (R.CEL/'attempt48_manifests').iterdir()}
        outcome=json.loads((tmp/'outcomes48.json').read_text())
    else:
        outcome,proof_copy=portable_composite48(source_cel,tmp)
        assert proof_copy['no_hashed_plan_MF_source_input_rewrite'] is True
        assert proof_copy['no_native_generation'] is True
        assert outcome['completed_names']==origin['completed_names']
        assert outcome['original_failed_attempts']==origin['original_failed_attempts']
        assert outcome['actual_started_events']==origin['actual_started_events']==25
    monkeypatch.setattr(R,'CEL',tmp)
    for attr,leaf in [('OUTCOMES48','outcomes48.json'),('CENSUS48','terminal_census48.json'),
                      ('SELECTION48','selection48.csv'),('VOL48','vol_krug48.json')]:
        monkeypatch.setattr(RUN,attr,tmp/leaf)
    opened={(r['s3'],r['s4']) for r in V.read_rows(tmp/'vorota.csv')}
    if version=='declared24-partial-family48-v1':
        RUN.validate_outcomes48(outcome,outcome['completed_names'],ledger_path=tmp/'attempts48.jsonl')
    else:
        RUN.validate_saved_outcomes48(outcome,outcome['completed_names'])
    completed=set(outcome['completed_names']);registry=pd.read_csv(tmp/'reestr.csv')
    assert set(registry.loc[registry.krug==48,'name'])==completed
    assert all(not (tmp/x['name']/'daily.parquet').exists() for x in outcome['blocked_points'])
    families=RUN.family_complete48(completed)
    free=next((p.name for p in G.dv_points() if families[p.fam.rstrip('0')]
               and p.name in completed and (tmp/p.name/'daily.parquet').is_file()
               and (G.S3H,p.name) not in opened),None)
    if free is None:
        # Genuine partial result: no pass/native/gate is invented to satisfy integration.
        names={p.name for p in G.krug48()};passes=V.read_rows(tmp/'propuska.csv')
        assert not any(r.get('s4') in names for r in passes)
        before_gate=(tmp/'vorota.csv').read_bytes();called=[]
        def forbidden(*a,**kw):called.append(True);raise AssertionError('market reached without48 pass')
        with pytest.raises(SystemExit,match='нет в'):
            V.open_pair(G.S3H,G.dv_points()[0].name,propusk=tmp/'propuska.csv',
                        vorota=tmp/'vorota.csv',outroot=tmp/'vorota',loader=forbidden,loader3=forbidden)
        assert called==[] and (tmp/'vorota.csv').read_bytes()==before_gate
        monkeypatch.setattr(V,'VOROTA',tmp/'vorota.csv');monkeypatch.setattr(R,'CEL',tmp)
        last=int(V.read_rows(tmp/'vorota.csv')[-1]['num'])
        assert SV.cmd_svod(path=tmp/'svod48.md')['open']==last
        IT3.cmd_itog3(last,path=tmp/'itog48.md',journal=tmp/'ustoj.csv',now='2026-12-11 12:00:00')
        assert IT.check_itog()==[] and IT2.check_itog2()==[]
        CEL.cmd_check()
        assert capsys.readouterr().out.strip().endswith('OK')
        assert {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in protect}==before
        return
    # Original genuine dv/exd opening path, now chooses any proven complete family.
    for native in R.load_series(tmp/free/'daily.parquet'):
        assert np.isfinite(native.P).all() and np.isfinite(native.G).all()

    rate=actual_performance_rate();mp=pytest.MonkeyPatch();result=[]
    try:
        for s3,s4 in [(G.S3H,free),(G.S3H[:-3]+'+exd',free[:-3]+'+exd')]:
            _,kw=open_kw(tmp,mp,s3,s4,kr=rate)
            kw.update(propusk=tmp/'propuska.csv',vorota=tmp/'vorota.csv',outroot=tmp/'vorota',loader3=integration_gate_market)
            result.append(V.open_pair(s3,s4,bundle_factory=synthetic_bundle,**kw))
    finally:mp.undo()
    monkeypatch.setattr(V,'VOROTA',tmp/'vorota.csv');monkeypatch.setattr(R,'CEL',tmp)
    assert SV.cmd_svod(path=tmp/'svod48.md')['open']==result[-1]['num']
    report=IT3.cmd_itog3(result[0]['num'],path=tmp/'itog48.md',journal=tmp/'ustoj.csv',now='2026-12-11 12:00:00')
    assert report['twin']==result[-1]['num']
    assert IT.check_itog()==[] and IT2.check_itog2()==[]
    CEL.cmd_check()
    assert capsys.readouterr().out.strip().endswith('OK')
    assert {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in protect}==before


def test_public_runtime_modules_and_catalogue_import_and_call_without_market():
    # Full runtime imports, not AST-only: catches undefined import/wiring regressions.
    G=module('cel_grid48');C=module('cel_cmd48');RUN=module('cel_run48')
    for p in G.krug48():
        assert G.parse_name(p.name)==(p.q48_kind,p.q48_x,p.q48_y,'+dv' if p.name.endswith('+dv') else '')
        assert p.name in G.all_by_name48()
    assert callable(C.append48) and callable(RUN.development_ledger48)

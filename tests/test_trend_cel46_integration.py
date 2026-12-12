"""Required after genuine development46 integration; never auto-skip/fullcopy fallback."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from adapter46 import ROOT,module


def synthetic_bundle(mk,mode):
    DIV=module('cel_div');R9=module('cel_run9')
    svod=pd.DataFrame([('AFLT',pd.Timestamp('2023-05-10'),8.,
        pd.Timestamp('2023-04-01'),1,1)],columns=DIV.COLS)
    return R9.Bundle(mk,mode,svod=svod)


def test_original17_zero_inactive_not_active_only():
    M=module('cel_metr');PICK=module('cel_select46')
    dates=np.datetime64('2020-01-01')+np.arange(40).astype('timedelta64[D]')
    pos=np.ones((40,17));pos[:,-1]=0
    gross=np.tile(np.r_[np.full(22,.01),np.full(18,-.01)][:,None],(1,17));gross[:,-1]=0
    zero=np.zeros_like(pos)
    w=M.Wide(dates,pos,gross,zero,zero,zero,np.ones_like(pos,bool))
    assert PICK.orig_share(w,np.ones(40,bool))==pytest.approx(55*16/17,abs=1e-12,rel=0)


def test_control_floor_and_C02_comparison_remain_separate(tmp_path,monkeypatch):
    G=module('cel_grid46');C=module('cel_cmd46');R=module('cel_run');PICK=module('cel_select46')
    monkeypatch.setattr(R,'CEL',tmp_path)
    old=tmp_path/G.S4X/'daily.parquet';new=tmp_path/G.CONTROL/'daily.parquet'
    for p in (old,new):p.parent.mkdir(parents=True);p.write_bytes(p.parent.name.encode())
    values={G.S4X:51.882352941176464,G.CONTROL:52.57058823529411}
    dates=np.array(['2020-01-01'],dtype='datetime64[D]')
    monkeypatch.setattr(R,'load_series',lambda path:(type('SyntheticWide',(),{'dates':dates,'marker':Path(path).parent.name})(),None))
    monkeypatch.setattr(PICK,'orig_share',lambda w,mask:values[w.marker])
    result=C.measure_control(old)
    assert result['wr_orig']==values[G.S4X] and result['comparison_wr_orig']==values[G.CONTROL]
    assert result['sha256']==hashlib.sha256(old.read_bytes()).hexdigest()
    assert result['comparison_sha256']==hashlib.sha256(new.read_bytes()).hexdigest()


def test_fullcopy_open_svod_itog_and_check_without_ROOTwrites(tmp_path_factory,monkeypatch,capsys):
    # No fake development namespace: run only after real dev46 rows are installed.
    G=module('cel_grid46');R=module('cel_run');V=module('cel_vorota');CEL=module('cel')
    SV=module('cel_svod');IT3=module('cel_itog3');IT=module('cel_itog');IT2=module('cel_itog2')
    from test_trend_cel14 import copy_dir
    from test_trend_cel12 import open_kw
    from trend_gate_fixture3839 import integration_gate_market,actual_performance_rate
    protect=[R.REESTR,V.VOROTA,ROOT/'docs/plany/trend/CEL_SVOD.md',ROOT/'docs/plany/trend/CEL_ITOG3.md']
    before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in protect}
    tmp=tmp_path_factory.mktemp('cel46integration');copy_dir(R.CEL,tmp)
    opened={(r['s3'],r['s4']) for r in V.read_rows(tmp/'vorota.csv')}
    free=next(p.name for p in G.dv_points() if p.fam=='G46A' and (G.S3H,p.name) not in opened)
    rate=actual_performance_rate();mp=pytest.MonkeyPatch();result=[]
    try:
        for s3,s4 in [(G.S3H,free),(G.S3H[:-3]+'+exd',free[:-3]+'+exd')]:
            _,kw=open_kw(tmp,mp,s3,s4,kr=rate)
            kw.update(propusk=tmp/'propuska.csv',vorota=tmp/'vorota.csv',outroot=tmp/'vorota',loader3=integration_gate_market)
            result.append(V.open_pair(s3,s4,bundle_factory=synthetic_bundle,**kw))
    finally:mp.undo()
    monkeypatch.setattr(V,'VOROTA',tmp/'vorota.csv');monkeypatch.setattr(R,'CEL',tmp)
    assert SV.cmd_svod(path=tmp/'svod46.md')['open']==result[-1]['num']
    report=IT3.cmd_itog3(result[0]['num'],path=tmp/'itog46.md',journal=tmp/'ustoj.csv',now='2026-12-11 12:00:00')
    assert report['twin']==result[-1]['num']
    assert IT.check_itog()==[] and IT2.check_itog2()==[]
    CEL.cmd_check()
    assert capsys.readouterr().out.strip().endswith('OK')
    assert {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in protect}==before


def test_public_runtime_modules_and_catalogue_import_and_call_without_market():
    # Full runtime imports, not AST-only: catches undefined import/wiring regressions.
    G=module('cel_grid46');C=module('cel_cmd46');RUN=module('cel_run46')
    for p in G.krug46():
        assert G.parse_name(p.name)==(p.q46_kind,p.q46_x,p.q46_y,'+dv' if p.name.endswith('+dv') else '')
        assert p.name in G.all_by_name46()
    assert callable(C.append46) and callable(RUN.development_ledger46)

"""Public cold A gate path: explicit synthetic cash/rates, no production fallback."""
import sys,subprocess,os
from pathlib import Path
import numpy as np,pandas as pd,pytest
import cel_vorota as V
import cel_ref43 as REF
import cel_grid43 as G
import cel_dannye as D
import cel_div as DIV


def test_missing_custom_bundle_factory_refused_before_any_reader_rate_or_gate(tmp_path,monkeypatch):
    import chest_lib as CL
    from test_trend_cel12 import open_kw
    name=G.make43('G43A',63,0).name
    _,kw=open_kw(tmp_path,monkeypatch,G.S3H,name)
    kw['kr']=None;seen=[]
    def forbidden(*a,**kw):seen.append(True);raise AssertionError('IO reached')
    monkeypatch.setattr(CL,'kr_diss',forbidden);monkeypatch.setattr(D,'gate',forbidden)
    monkeypatch.setattr(DIV,'read_svod',forbidden);kw['loader3']=forbidden
    with pytest.raises(ValueError,match='bundle_factory'):V.open_pair(G.S3H,name,**kw)
    assert seen==[] and not (tmp_path/'vorota.csv').exists()


def cold_gate(directory):
    from test_trend_cel43_integration import synthetic_timed_gate,synthetic_bundle_factory
    from test_trend_cel12 import open_kw
    import cel_run as R
    import cel_bd as BD
    path=Path(directory);path.mkdir();mp=pytest.MonkeyPatch()
    name=G.make43('G43A',63,0).name
    # Distinct explicit report RF versus effective signal schedule from loader.
    report=pd.Series(.123,index=pd.date_range('2019-01-01','2026-02-03'))
    _,kw=open_kw(path,mp,G.S3H,name,kr=report);kw['loader3']=synthetic_timed_gate
    calls=[];real=REF.prepare_reference
    def checked(bundle,rate=None):
        assert rate is bundle.mk.rate and not np.all(rate.values==.123)
        calls.append(True);return real(bundle,rate)
    def forbidden(*a,**kw):raise AssertionError('synthetic gate tried production IO')
    mp.setattr(REF,'prepare_reference',checked)
    mp.setattr(DIV,'read_svod',forbidden);mp.setattr(D,'read_rate',forbidden)
    import cel_dannye3 as D3
    mp.setattr(D3,'read_hourly',forbidden);mp.setattr(D,'read_imoex',forbidden)
    try:row=V.open_pair(G.S3H,name,bundle_factory=synthetic_bundle_factory,**kw)
    finally:mp.undo()
    assert row['num']==1 and calls==[True]
    for strat,n in [('S3',G.S3H),('S4',name)]:
        w=R.load_series(path/'vorota'/'1'/(n+'.parquet'))[0]
        assert np.any(w.P!=0) and np.isfinite(w.G).all()
    assert BD.check_bd(path/'vorota.csv',path/BD.NAME,report)==[]


def test_public_gate43A_fresh_interpreter_without_warmed_run_cache(tmp_path):
    # No gate/model market files are read; this child only constructs artificial frames.
    overlay=os.environ.get('TREND43_BOOTSTRAP')
    bootstrap=Path(overlay).read_text().split('import pytest')[0] if overlay else 'import sys\nsys.path[:]=%r\n'%list(sys.path)
    source=bootstrap+'\nfrom test_trend_cel43_cold import cold_gate\ncold_gate(%r)\n'%str(tmp_path/'cold')
    result=subprocess.run([sys.executable,'-c',source],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr


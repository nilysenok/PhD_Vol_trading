"""Before any long canonical check: real RF, saved chronology, E and rounding."""
import sys,json,copy
from pathlib import Path
ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
sys.path[:0]=[str(ROOT/'scripts/trend'),str(ROOT/'tests')]
import numpy as np
import pandas as pd
import pytest
import cel_run as R,cel_vorota as V,cel_kal as K,cel_kalchk as KC,cel_bd as BD
import cel_grid38 as G38,cel_grid39 as G39
from trend_gate_fixture3839 import integration_gate_market,actual_performance_rate
from test_trend_cel12 import open_kw


def oracle(w,rate,start,end,years):
    mask=(w.dates>=np.datetime64(start))&(w.dates<=np.datetime64(end));dates=w.dates[mask]
    n=np.sum(w.M[mask],axis=0);assert np.all(n==len(dates))
    assert np.isfinite(w.P[mask]).all() and np.isfinite(w.G[mask]).all() and np.isfinite(w.C[mask]).all()
    # Ordinary axis reductions, independent of production matmul helpers.
    net=(w.G[mask]-w.C[mask]).mean(axis=1);expo=np.abs(w.P[mask]).mean(axis=1)
    rf=rate.reindex(pd.DatetimeIndex(dates)).ffill().bfill().to_numpy()/365
    cd=np.r_[1,np.diff(dates).astype('timedelta64[D]').astype(float)]
    total=net+np.maximum(0,1-expo)*rf*cd-np.maximum(0,expo-1)*(rf*365+.02)/365
    sh=round(float((total-rf*cd).mean()*np.sqrt(252)/total.std(ddof=1)),3) if total.std(ddof=1)>1e-12 else 0.
    per_net=(w.G[mask]-w.C[mask]).sum(axis=0)*100
    counts=w.E[mask][1:].sum(axis=0)
    return dict(sharpe=sh,sharpe_kal=round(sh*np.sqrt(len(dates)/years/252),3),
                ret_k=float(np.mean([round(x/years,2) for x in per_net])),
                tpy_k=float(np.mean([round(x/years,1) for x in counts])))


@pytest.mark.parametrize('which',[38,39])
def test_consistent_fake_open_and_saved_checker_with_rf_e_and_calendar_mutations(tmp_path,which):
    grid=G38 if which==38 else G39;candidate=grid.dv_points()[0].name
    rate=actual_performance_rate();patch=pytest.MonkeyPatch();rows=[]
    try:
        for s3,s4 in [(grid.S3H,candidate),(grid.S3H[:-3]+'+exd',candidate[:-3]+'+exd')]:
            _,kw=open_kw(tmp_path,patch,s3,s4,kr=rate)
            kw['loader3']=integration_gate_market
            rows.append(V.open_pair(s3,s4,**kw))
    finally:patch.undo()  # All fake source mocks gone before strict saved checks.
    vr=tmp_path/'vorota.csv';kf=tmp_path/K.NAME;bd=tmp_path/BD.NAME
    dop=V.read_dop(tmp_path/V.DOP_NAME)[1]
    assert KC.check_vorota_k(vr,kf,dop,actual_performance_rate())==[]
    assert BD.check_bd(vr,bd,actual_performance_rate())==[]
    saved=K.read_csv_rows(kf);numbers=[]
    for row in rows:
        for strat in ('S3','S4'):
            path=tmp_path/'vorota'/str(row['num'])/(row[strat.lower()]+'.parquet')
            w=R.load_series(path)[0]
            assert all(np.array_equal(w.M[:,0],w.M[:,j]) for j in range(17))
            assert w.dates[0]==np.datetime64('2022-01-03') and w.dates[-1]==np.datetime64('2026-02-03')
            # Warm-up phases stay open for dv; exd may create real cuts/reentries.
            assert np.isfinite(w.E).all() and (w.E>=0).all()
            assert np.any(w.P!=0)  # Quality phases admitted during warm-up, no vacuous flat S4.
            if not row[strat.lower()].endswith('+exd'):assert w.E[1:].sum()==0
            for key,start,end,years in K.PERIODS[:2]:
                expected=oracle(w,rate,start,end,years)
                actual=next(x for x in saved if int(x['num'])==row['num'] and x['period']==key)
                for field,value in expected.items():assert float(actual[strat+'_'+field])==pytest.approx(value,abs=1e-8)
                numbers.append(dict(num=row['num'],strat=strat,period=key,**expected))
    # Wrong RF is detected even with otherwise identical saved P/G/C/E/M.
    wrong=pd.Series(.08,index=rate.index)
    assert any('sharpe' in x for x in KC.check_vorota_k(vr,kf,dop,wrong))
    # Corrupted E and missing calendar coverage are independently detected.
    path=tmp_path/'vorota'/'1'/(grid.S3H+'.parquet');original=path.read_bytes()
    q=pd.read_parquet(path);q.loc[q.index[1],'entries']+=100;q.to_parquet(path,index=False)
    assert KC.check_vorota_k(vr,kf,dop,rate)
    path.write_bytes(original)
    q=pd.read_parquet(path);q=q[q.date>=pd.Timestamp('2023-01-01')];q.to_parquet(path,index=False)
    assert KC.check_vorota_k(vr,kf,dop,rate)
    path.write_bytes(original)
    assert KC.check_vorota_k(vr,kf,dop,rate)==[]
    (tmp_path/'fixture_proof.json').write_text(json.dumps(numbers,indent=2))

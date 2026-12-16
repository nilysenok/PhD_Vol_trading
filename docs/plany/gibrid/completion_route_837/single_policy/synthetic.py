"""Synthetic only. AST extracts arithmetic definitions, executes no project imports."""
from pathlib import Path
from types import SimpleNamespace
import ast,json,math
import numpy as np
import pandas as pd
from scipy import stats
import api
ROOT=Path(__file__).resolve().parents[5]

def extracted(path,names,scope):
    tree=ast.parse(path.read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes)==len(names)
    code=ast.Module(body=nodes,type_ignores=[])
    exec(compile(code,str(path),'exec'),scope)
    return scope

def main():
    stat=extracted(ROOT/'models_v2/gl3v/stat/core.py',['nw_lrv','hln_factor'],dict(np=np,math=math))
    ref=extracted(ROOT/'models_v2/gl3v/gibrid/znach.py',['lag_nw','dm','holm'],
      dict(np=np,math=math,sps=stats,core=SimpleNamespace(**{k:stat[k] for k in ('nw_lrv','hln_factor')})))
    tab=extracted(ROOT/'models_v2/gl3v/tab3/metr.py',['rmse','mae'],dict(np=np,spec=SimpleNamespace(SCALE=1.e4)))
    rng=np.random.default_rng(6006)
    for h in api.H:
        d=rng.normal(.001,.05,401);own=api.dm(d,h);legacy=ref['dm'](d,h)
        for k in legacy:np.testing.assert_allclose(own[k],legacy[k],atol=1.e-12,rtol=1.e-12)
    zero=api.dm(np.zeros(100),22);assert np.isnan(zero['dm']) and zero['p2']==1
    p=np.array([.01,.01,.9,.03,.005,.2,.3,.4,.7]);np.testing.assert_array_equal(api.holm(p),ref['holm'](p))
    def panel(years,h):
        data=[]
        for year in years:
            for k,date in enumerate(pd.bdate_range(f'{year}-01-01',periods=90)):
                for j in range(17):
                    if j==2 and k%7==0:continue
                    y=float(np.exp(rng.normal(0,.3)));f=y*np.exp(rng.normal(0,.2))
                    loss=y/f-np.log(y/f)-1
                    data.append(dict(date=date,ticker=f'T{j:02}',tp=date+pd.Timedelta(days=h*2),rv=y,forecast=f,
                        loss_harj=loss+.01,loss_xgb=loss+float(rng.uniform(0,.02)),loss_lgbm=loss+float(rng.uniform(0,.03))))
        return pd.DataFrame(data)
    full={h:panel((2017,2019,2022),h) for h in api.H};test={h:panel((2019,),h) for h in api.H}
    metrics,dm,daily=api.evaluate(full,test,'ONE_REGISTERED_POLICY')
    assert len(metrics)==9 and len(dm)==27
    for row in metrics.itertuples():
        q=(test if row.period=='T2019' else full)[row.h]
        if row.period=='full_bez2022':q=q.loc[q.date.dt.year.ne(2022)]
        np.testing.assert_allclose(row.rmse,tab['rmse'](q.rv,q.forecast.to_numpy()[:,None]),atol=1.e-10)
        np.testing.assert_allclose(row.mae,tab['mae'](q.rv,q.forecast.to_numpy()[:,None]),atol=1.e-10)
        pooled=np.sqrt(np.mean((q.rv-q.forecast)**2))*1.e4
        personal=np.mean(q.assign(e=(q.rv-q.forecast)**2).groupby('ticker').e.mean()**.5)*1.e4
        assert abs(pooled-personal)>1.e-6
    for period,g in dm.groupby('period'):
        np.testing.assert_array_equal(g.p2_holm9_benchmarks_period,ref['holm'](g.p2))
    hg=dm.loc[dm.benchmark.eq('harj')]
    np.testing.assert_array_equal(hg.p2_holm9_periods_harj,ref['holm'](hg.p2))
    # Family scopes differ; rows are not duplicated/padded to manufacture nine.
    assert hg.p2_holm9_periods_harj.notna().all()
    assert dm.loc[dm.benchmark.ne('harj'),'p2_holm9_periods_harj'].isna().all()
    def refused(change):
        copy={h:q.copy() for h,q in full.items()};change(copy)
        try:api.evaluate(copy,test,'ONE')
        except (ValueError,AssertionError):return
        raise AssertionError('invalid panel accepted')
    refused(lambda x:x[1].__setitem__('forecast',np.nan))
    refused(lambda x:x[1].__setitem__('loss_lgbm',np.nan))
    refused(lambda x:x.__setitem__(1,pd.concat([x[1],x[1].iloc[:1]])))
    refused(lambda x:x.__setitem__(1,x[1].loc[x[1].ticker.ne('T00')]))
    report=dict(passed=True,synthetic_only=True,real_panels_read=False,model_imports=False,
       metrics=9,dm_rows=27,holm9_families=['benchmarks_period','periods_harj'],ast_reference_agreement=True)
    (Path(__file__).parent/'synthetic_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS synthetic single-policy metric/DM-NW/HLN/two Holm9 families/strict refusals')

if __name__=='__main__':main()

"""Independent mature market forecast-innovation transfer, K96–98."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('pool',Path(__file__).with_name('krugi90_92.py'))
pool=importlib.util.module_from_spec(spec);spec.loader.exec_module(pool)
spec=importlib.util.spec_from_file_location('prior',Path(__file__).with_name('krugi87_89.py'))
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
prev=prior.prev;lead=prior.lead;ROOT=prior.ROOT
inputs=prior.inputs
RULES={n:('N1','N5','N22') for n in (93,94,95)}


def observations(p):
    assert not p.duplicated(['ticker','tp']).any() and p.tp.gt(p.date).all()
    r=(p.rv/p.P).to_numpy();assert np.isfinite(r).all() and (r>0).all()
    stats=pd.DataFrame({'ticker':p.ticker,'tp':p.tp,'ratio':r}).groupby('tp').agg(value=('ratio','mean'),papers=('ticker','nunique'))
    stats=stats.loc[stats.papers.ge(12)]
    return pd.Series(np.clip(np.log(stats.value),-np.log(4),np.log(4)),index=stats.index)


@lru_cache(None)
def series(period,n,h):
    if n==93:return observations(pool.source(period,h))
    if n==94:return observations(pool.source(period,5 if h==1 else 1))
    combined=pd.concat([observations(pool.source(period,k)).rename(k) for k in (1,5,22)],axis=1,join='inner')
    same=(combined.min(axis=1)>0)|(combined.max(axis=1)<0)
    return combined.median(axis=1).where(same,0.)


def transfer(dates,history,window):
    history=history.sort_index();cumulative=np.r_[0.,history.to_numpy().cumsum()]
    end=history.index.searchsorted(dates,side='left');begin=np.maximum(0,end-window)
    enough=end>=window
    average=np.zeros(len(dates));average[enough]=(cumulative[end[enough]]-cumulative[begin[enough]])/window
    multiplier=np.exp(.5*average)
    return multiplier,end


def forecasts(rows,h,n,events,prices):
    base=lead.status.forecast(rows,h,44,events,prices);p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=base.H44_W75
    period=rows.period_tag.iloc[0];source=pool.source(period,h)
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],source[['ticker','date','tp','rv']],check_exact=True)
    p['P']=source.P.to_numpy();history=series(period,n,h);out={}
    for rule in RULES[n]:
        multiplier,used=transfer(p.date,history,int(rule[1:]))
        value=p.copy();value['M']=multiplier;value['count']=used
        last=np.full(len(p),np.datetime64('NaT'),dtype='datetime64[ns]');valid=used>0;last[valid]=history.index.to_numpy()[used[valid]-1]
        value['last']=last;value[f'H{n}_{rule}']=p.P*multiplier;out[rule]=value
    return out


def audit(n):
    events,prices=inputs();root=ROOT/f'krug_{n}';data=Path('data/regen/gl3v_gibrid')/f'krug_{n}'
    rez=pd.read_csv(root/'REZ.csv').set_index(['h','period','pravilo'])
    dm=pd.read_csv(root/'ZNACH.csv').set_index(['h','period','pravilo'])
    err=pd.read_csv(root/'RMSE_MAE.csv').set_index(['h','period','pravilo'])
    cover=pd.read_csv(root/'COVERAGE.csv').set_index(['h','period','pravilo'])
    papers=pd.read_csv(root/'PO_BUMAGAM.csv').set_index(['h','period','pravilo','ticker'])
    annual=pd.read_csv(root/'PO_GODAM.csv').set_index(['h','period','pravilo','year'])
    pvalues={};checked=0;maximum=0.
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            raw=prev.source(period,h).assign(period_tag=period);p_all=forecasts(raw,h,n,events,prices)
            for rule in RULES[n]:
                p=p_all[rule];name=f'H{n}_{rule}';saved=pd.read_parquet(data/f'{name}_{period}_h{h}.parquet')
                for col in (name,'baseline','baseline_reference','P','M'):
                    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14)
                    maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
                for col in ('last','count'):np.testing.assert_array_equal(p[col],saved[col])
                assert cover.loc[(h,period,name),'changed']==saved[name].ne(saved.baseline_reference).sum()
                for label,g in [(period,p)]+([('full_bez2022',p.loc[p.date.dt.year.ne(2022)])] if period=='full' else []):
                    key=(h,label,name)
                    np.testing.assert_allclose(prev.a.old.qlike(g,name),rez.loc[key,'m17'],rtol=1e-12,atol=1e-14)
                    np.testing.assert_allclose(prev.a.old.qlike(g,name)-prev.a.old.qlike(g,'baseline_reference'),rez.loc[key,'delta_vs_H44_W75'],rtol=1e-10,atol=1e-14)
                    pvalues[key]=prev.a.old.pvalue(g,name,h)
                    np.testing.assert_allclose(pvalues[key],dm.loc[key,'p2'],rtol=1e-10,atol=1e-14)
                    np.testing.assert_allclose([np.sqrt(np.mean((g[name]-g.rv)**2)),np.mean(abs(g[name]-g.rv))],err.loc[key,['rmse','mae']],rtol=1e-12,atol=1e-14)
                for ticker,g in p.groupby('ticker'):np.testing.assert_allclose(prev.a.old.qlike(g,name),papers.loc[(h,period,name,ticker),'qlike'],rtol=1e-12,atol=1e-14)
                for year,g in p.groupby(p.date.dt.year):np.testing.assert_allclose(prev.a.old.qlike(g,name),annual.loc[(h,period,name,year),'m17'],rtol=1e-12,atol=1e-14)
    for rule in RULES[n]:
        name=f'H{n}_{rule}'
        for periods,col in [(['full'],'p2_holm3'),(['extended'],'p2_holm3'),(['full','T2019','full_bez2022'],'p2_holm9')]:
            keys=[(h,p,name) for p in periods for h in (1,5,22)]
            np.testing.assert_allclose(prev.a.old.holm([pvalues[k] for k in keys]),[dm.loc[k,col] for k in keys],rtol=1e-10,atol=1e-14)
    lead.audit_registry(n)
    print(n,checked,'forecast/input/addition comparisons; maximum',maximum,'QLIKE/DM/Holm/metrics/coverage: PASS')


if __name__=='__main__':
    import sys
    for n in list(map(int,sys.argv[1:])) or [93,94,95]:audit(n)

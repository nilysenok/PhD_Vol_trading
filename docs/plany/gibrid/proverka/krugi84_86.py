"""Independent PUBLIC-calendar priority and multiscale risk aggregates."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('gaps',Path(__file__).with_name('krugi81_83.py'))
gaps=importlib.util.module_from_spec(spec);spec.loader.exec_module(gaps)
spec=importlib.util.spec_from_file_location('calendar_audit',Path(__file__).with_name('krugi72_74.py'))
calendar_audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(calendar_audit)
prev=gaps.prev;lead=gaps.lead;ROOT=gaps.ROOT;states=gaps.states
inputs=gaps.inputs
RULES={n:('A','G','R') for n in (84,85,86)}


@lru_cache(None)
def market(period,dates,upper):
    raw=states.source({'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period])
    keys=pd.MultiIndex.from_product([sorted(raw.ticker.unique()),dates],names=['ticker','date']).to_frame(index=False)
    x=states.design(raw,keys);out={}
    for col in ('d1','d5','d22'):
        grouped=x[col].replace([np.inf,-np.inf],np.nan).groupby(x.date)
        q=grouped.quantile(.75) if upper else grouped.median()
        out[col]=q.where(grouped.count().ge(12),0.)
    return pd.DataFrame(out)


@lru_cache(None)
def published_calendar(period,h):
    keys=prev.source(period,h)[['ticker','date']]
    return calendar_audit.schedule(keys,h,'PUBLIC')


def aggregate(z,rule):
    if rule=='A':return np.mean(z,axis=1)
    if rule=='G':return np.exp(np.mean(np.log(z),axis=1))
    return np.sqrt(np.mean(z*z,axis=1))


def forecasts(rows,h,n,events,prices,published=None,levels=None):
    original=lead.status.forecast(rows,h,44,events,prices);p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=original.H44_W75
    period=p.period_tag.iloc[0];cal=gaps.project(p.date,h);p[['Q_fixed','L','U']]=cal
    published=published_calendar(period,h) if published is None else published
    # PUBLIC categories are those available at each historical forecast date.
    total,count=calendar_audit.ratios(p,pd.Series(0.,index=p.index).where(published.special))
    m=(total+17)/(count+17)
    med=market(period,tuple(sorted(p.date.unique())),n==85).reindex(p.date) if levels is None else levels
    z=np.exp(med[['d1','d5','d22']].to_numpy());out={}
    for rule in RULES[n]:
        Z=aggregate(z,rule);x=p.U.to_numpy()*np.maximum(0,Z-1)
        if n==84:x*=Z
        elif n==86:x*=z.max(axis=1)/z.min(axis=1)
        x=np.where(p.date.dt.dayofweek<5,x,0.)
        value=p.copy();value[['Q','special','first']]=published;value['X']=np.where(published.special,0.,x);value['M']=m;value['used']=count.astype(int)
        value[f'H{n}_{rule}']=p.baseline_reference+p.baseline*np.where(published.special,m-1,x)
        out[rule]=value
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
                for col in (name,'baseline','baseline_reference','X','M'):
                    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14)
                    maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
                for col in ('Q','Q_fixed','L','U','special','first','used'):np.testing.assert_array_equal(p[col],saved[col])
                assert cover.loc[(h,period,name),'changed']==p[name].ne(p.baseline_reference).sum()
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
    for n in list(map(int,sys.argv[1:])) or [84,85,86]:audit(n)

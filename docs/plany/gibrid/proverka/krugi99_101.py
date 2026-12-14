"""Independent strictly past RVI premium; run only after provenance clearance."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('composite',Path(__file__).with_name('krugi84_86.py'))
composite=importlib.util.module_from_spec(spec);spec.loader.exec_module(composite)
spec=importlib.util.spec_from_file_location('innovations',Path(__file__).with_name('krugi93_95.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
prev=old.prev;lead=old.lead;ROOT=old.ROOT;inputs=old.inputs;pool=old.pool
RULES={n:('N22','N63','N252') for n in (99,100,101)}
ENDS={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}


def normalize(raw,end):
    p=raw.loc[raw.date.le(pd.Timestamp(end))&raw.close_RVI.gt(0)&np.isfinite(raw.close_RVI),['date','close_RVI']].drop_duplicates()
    assert not p.date.duplicated().any(),'Conflicting positive RVI prices on a date'
    return p.set_index('date').close_RVI.sort_index()


@lru_cache(None)
def closes(period):
    raw=pd.read_parquet(prev.PRICE,columns=['date','close_RVI'],filters=[('date','<=',pd.Timestamp(ENDS[period]))])
    assert raw.date.max()<=pd.Timestamp(ENDS[period])
    return normalize(raw,ENDS[period])


def ratios(dates,index,window):
    cache={};q=[];last=[]
    for date in dates:
        if date not in cache:
            pos=index.index.searchsorted(date,side='left');value=np.nan;observed=pd.NaT
            if pos:
                observed=index.index[pos-1]
                if pos>=window+1 and (date-observed).days<=7:
                    median=float(np.median(index.to_numpy()[pos-window-1:pos-1]));value=float(index.iloc[pos-1]/median)
            cache[date]=(value,observed)
        value,observed=cache[date];q.append(value);last.append(observed)
    return np.asarray(q),pd.DatetimeIndex(last)


@lru_cache(None)
def realized(period,dates):
    raw=composite.states.source(ENDS[period]);keys=pd.MultiIndex.from_product([sorted(raw.ticker.unique()),dates],names=['ticker','date']).to_frame(index=False)
    x=composite.states.design(raw,keys);columns=['d1','d5','d22'];x[columns]=x[columns].replace([np.inf,-np.inf],np.nan)
    grouped=x.groupby('date')[columns];med=grouped.median();enough=grouped.count().ge(12).all(axis=1)
    return np.exp(med.mean(axis=1)).where(enough)


def forecasts(rows,h,n,events,prices):
    baseline=lead.status.forecast(rows,h,44,events,prices);p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=baseline.H44_W75
    period=rows.period_tag.iloc[0];source=pool.source(period,h)
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],source[['ticker','date','tp','rv']],check_exact=True)
    p['P']=source.P.to_numpy()
    if n==100:active=(composite.gaps.project(p.date,h).U.to_numpy()>0)&(p.date.dt.dayofweek.to_numpy()<5)&(~composite.published_calendar(period,h).special.to_numpy())
    if n==101:Z=p.date.map(realized(period,tuple(sorted(p.date.unique())))).to_numpy()
    out={}
    for rule in RULES[n]:
        q,last=ratios(p.date,closes(period),int(rule[1:]))
        if n==99:m=np.sqrt(q)
        elif n==100:m=np.where(active,np.maximum(1,q)**2,1.)
        else:m=(q*q/Z)**.25
        value=p.copy();value['q']=q;value['rvi_date']=last;value['M']=np.where(np.isnan(m),1.,m)
        value[f'H{n}_{rule}']=p.P*value.M;out[rule]=value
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
                for col in (name,'baseline','baseline_reference','P','M','q'):
                    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14)
                    maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
                for col in ('rvi_date',):np.testing.assert_array_equal(p[col],saved[col])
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
    for n in list(map(int,sys.argv[1:])) or [99,100,101]:audit(n)

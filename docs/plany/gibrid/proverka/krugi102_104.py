"""Independent duration, peak and integrated RVI stress on fixed holidays."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('rvi_audit',Path(__file__).with_name('krugi99_101.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
prev=old.prev;lead=old.lead;ROOT=old.ROOT;inputs=old.inputs;pool=old.pool;composite=old.composite
RULES={n:('N5','N22','N63') for n in (102,103,104)}


def geometric_premium(index):
    values=index.to_numpy();a=np.full(len(values),np.nan)
    for i in range(252,len(values)):
        q=[values[i]/np.median(values[i-N:i]) for N in (22,63,252)]
        a[i]=np.exp(np.mean(np.log(q)))
    return pd.Series(a,index=index.index)


@lru_cache(None)
def premium(period):return geometric_premium(old.closes(period))


def measures(dates,series,N):
    cache={};rows=[]
    for date in dates:
        if date not in cache:
            pos=series.index.searchsorted(date,side='left');result=(np.nan,np.nan,np.nan,np.nan,pd.NaT)
            if pos:
                observed=series.index[pos-1];window=series.iloc[max(0,pos-N):pos].to_numpy()
                if pos>=N and (date-observed).days<=7 and len(window)==N and np.isfinite(window).all():
                    result=(window[-1],float(np.mean(window>1)),float(window.max()),float(np.mean(np.maximum(0,window*window-1))),observed)
                else:result=(*result[:4],observed)
            cache[date]=result
        rows.append(cache[date])
    return pd.DataFrame(rows,columns=['a','f','b','c','rvi_date'])


def multiplier(stats,n,active):
    latest=np.maximum(1,stats.a.to_numpy())
    if n==102:value=latest**(2+2*stats.f.to_numpy())
    elif n==103:value=latest**2*np.maximum(1,stats.b.to_numpy())**2
    else:value=latest**2*(1+stats.c.to_numpy())
    return np.where(np.asarray(active)&np.isfinite(value),value,1.)


def forecasts(rows,h,n,events,prices):
    baseline=lead.status.forecast(rows,h,44,events,prices);p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=baseline.H44_W75
    period=rows.period_tag.iloc[0];source=pool.source(period,h)
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],source[['ticker','date','tp','rv']],check_exact=True)
    p['P']=source.P.to_numpy()
    active=(composite.gaps.project(p.date,h).U.to_numpy()>0)&(p.date.dt.dayofweek.to_numpy()<5)&(~composite.published_calendar(period,h).special.to_numpy())
    out={}
    for rule in RULES[n]:
        stats=measures(p.date,premium(period),int(rule[1:]));value=p.copy();value[stats.columns]=stats;value['active']=active
        value['M']=multiplier(stats,n,active);value[f'H{n}_{rule}']=p.P*value.M;out[rule]=value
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
                for col in ('rvi_date','active'):np.testing.assert_array_equal(p[col],saved[col])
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
    for n in list(map(int,sys.argv[1:])) or [102,103,104]:audit(n)

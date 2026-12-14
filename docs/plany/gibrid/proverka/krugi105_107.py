"""Independent fixed-session propagation of nine unmasked RVI premiums."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('rvi_stress',Path(__file__).with_name('krugi102_104.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
prev=old.prev;lead=old.lead;ROOT=old.ROOT;inputs=old.inputs;pool=old.pool;composite=old.composite
RULES={n:('L1','L2','L5') for n in (105,106,107)}


def working(day):return day.dayofweek<5 and (day.month,day.day) not in composite.gaps.FIXED


def shifted(day,offset):
    step=1 if offset>=0 else -1;left=abs(offset)
    while left:
        day+=pd.Timedelta(days=step)
        if working(day):left-=1
    return day


def opens_after_holiday(day):
    previous=day-pd.Timedelta(days=1);holiday=False
    while not working(previous):
        holiday |= previous.dayofweek<5 and (previous.month,previous.day) in composite.gaps.FIXED
        previous-=pd.Timedelta(days=1)
    return holiday


def weights(targets,n,length):
    cache={};out=[]
    for q in targets:
        if q not in cache:
            if n==107:
                terms=[float(opens_after_holiday(shifted(q,k)))*(1-abs(k)/(length+1)) for k in range(-length,length+1)]
            else:
                terms=[float(opens_after_holiday(shifted(q,-k if n==105 else k)))*2.**(-k) for k in range(length+1)]
            cache[q]=max(terms)
        out.append(cache[q])
    return np.asarray(out)


@lru_cache(None)
def premium(period,dates):
    dates=pd.Series(pd.DatetimeIndex(dates));levels=old.premium(period);bank=[]
    for n in (102,103,104):
        for window in (5,22,63):
            stats=old.measures(dates,levels,window);bank.append(old.multiplier(stats,n,np.ones(len(dates),bool)))
    return np.mean(bank,axis=0)


def forecasts(rows,h,n,events,prices):
    baseline=lead.status.forecast(rows,h,44,events,prices);p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=baseline.H44_W75
    period=rows.period_tag.iloc[0];source=pool.source(period,h)
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],source[['ticker','date','tp','rv']],check_exact=True)
    p['P']=source.P.to_numpy();p['B']=premium(period,tuple(p.date));p['Q']=composite.gaps.project(p.date,h).Q
    active=(p.date.dt.dayofweek.to_numpy()<5)&(~composite.published_calendar(period,h).special.to_numpy());out={}
    for rule in RULES[n]:
        w=np.where(active,weights(p.Q,n,int(rule[1:])),0.);value=p.copy();value['w']=w;value['M']=p.B.to_numpy()**w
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
                for col in (name,'baseline','baseline_reference','P','M','B','w'):
                    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14)
                    maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
                for col in ('Q',):np.testing.assert_array_equal(p[col],saved[col])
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
    for n in list(map(int,sys.argv[1:])) or [105,106,107]:audit(n)

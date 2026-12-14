"""Independent settlement-calendar dividend stage on nine fixed state rules."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('composite',Path(__file__).with_name('krugi84_86.py'))
composite=importlib.util.module_from_spec(spec);spec.loader.exec_module(composite)
spec=importlib.util.spec_from_file_location('dividends',Path(__file__).with_name('krugi63_65.py'))
dividends=importlib.util.module_from_spec(spec);spec.loader.exec_module(dividends)
prev=composite.prev;lead=composite.lead;ROOT=composite.ROOT
RULES={87:('FF','FB','PF'),88:('SOON','LATE','RAMP'),89:('CAP','ROOT','CROSS')}
inputs=dividends.inputs


@lru_cache(None)
def risk(period,h):
    p=prev.source(period,h).assign(period_tag=period);events,prices=inputs()
    base=(.25*p.f_harj+.75*p.B).to_numpy()
    # Recover multiplicative changes from each independently rebuilt forecast.
    # Subtract its F+D reference before averaging; this avoids retaining D.
    weights=[1+(frame[f'H{n}_{rule}'].to_numpy()-frame.baseline_reference.to_numpy())/base for n in (84,85,86) for rule,frame in composite.forecasts(p,h,n,events,prices).items()]
    return base*np.mean(weights,axis=0)


def exdate(record,origin,fixed):
    def business(t):return t.dayofweek<5 and (not fixed or (t.month,t.day) not in composite.gaps.FIXED)
    t=pd.Timestamp(record)
    while not business(t):t-=pd.Timedelta(days=1)
    if origin<pd.Timestamp('2023-07-31'):
        t-=pd.Timedelta(days=1)
        while not business(t):t-=pd.Timedelta(days=1)
    return t


def probability(dates,record,known,rule):
    days=np.maximum(0,(record-dates).dt.days.to_numpy());value=np.full(len(dates),.5)
    if rule=='SOON':value=1/(1+days/30)
    if rule=='LATE':value=1-.5/(1+days/30)
    if rule=='RAMP':value=np.maximum(0,1-days/90)
    if pd.notna(known):value=np.where(dates.ge(known),1.,value)
    return value


def amount(y,V,rule):
    square=y*y
    if rule=='CAP':return np.maximum(0,square-V)
    if rule=='ROOT':return np.hypot(V,square)-V
    if rule=='CROSS':return square+2*y*np.sqrt(V)/np.sqrt(np.pi)
    return square


def forecasts(rows,h,n,events,prices):
    p=lead.status.forecast(rows,h,44,events,prices);p['baseline_reference']=p.H44_W75
    p['baseline']=.25*p.f_harj+.75*p.B;period=rows.period_tag.iloc[0]
    V=risk(period,h);p['V']=V
    qfixed=composite.gaps.project(p.date,h).Q
    qpublic=composite.published_calendar(period,h).Q
    qpf=qfixed.where(p.date.lt('2025-03-01'),qpublic)
    p['Q']=qpublic;p['Q_fixed']=qfixed;p['PF']=qpf
    out={};unique_dates=p.date.unique()
    for rule in RULES[n]:
        addition=np.zeros(len(p));q=qfixed if n==87 and rule!='PF' else qpf
        for ev in events.itertuples():
            active=(p.ticker.eq(ev.ticker)&p.date.ge(ev.known)&(p.date.lt(ev.stop)|(ev.status=='утверждена'))).to_numpy()
            if not active.any():continue
            y=np.zeros(len(p));y[active]=ev.dps/p.price.to_numpy()[active];assert ((y>=0)&(y<1)).all()
            fixed=not(n==87 and rule=='FB')
            early=exdate(ev.record,pd.Timestamp('2019-01-01'),fixed);late=exdate(ev.record,pd.Timestamp('2024-01-01'),fixed)
            target=pd.Series(np.where(p.date.lt('2023-07-31'),early,late));hit=active&q.eq(target).to_numpy()
            term=probability(p.date,ev.record,ev.agm_known,rule)*amount(y,V,rule if n==89 else '')
            addition[hit]+=term[hit]
        value=p.copy();value['D']=addition;value[f'H{n}_{rule}']=V+addition;out[rule]=value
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
                for col in (name,'baseline','baseline_reference','V','D','price'):
                    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14)
                    maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
                for col in ('Q','Q_fixed','PF','price_date'):np.testing.assert_array_equal(p[col],saved[col])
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
    for n in list(map(int,sys.argv[1:])) or [87,88,89]:audit(n)

"""Independent fixed-holiday gaps and strictly past market state."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('states',Path(__file__).with_name('krugi66_71.py'))
states=importlib.util.module_from_spec(spec);spec.loader.exec_module(states)
spec=importlib.util.spec_from_file_location('old51',Path(__file__).with_name('krugi51_53.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
prev=old.prev;lead=old.lead;ROOT=old.ROOT
inputs=old.inputs
RULES={81:('ALL','WORK','ROOT'),82:('M1','M5','M22'),83:('D1','D5','D22')}
FIXED=[(1,d) for d in range(1,9)]+[(2,23),(3,8),(5,1),(5,9),(6,12),(11,4)]


def project(dates,h):
    cache={};rows=[]
    def working(t):return t.dayofweek<5 and (t.month,t.day) not in FIXED
    for date in dates:
        if date not in cache:
            q=date;left=h
            while left:
                q+=pd.Timedelta(days=1)
                if working(q):left-=1
            previous=q-pd.Timedelta(days=1)
            while not working(previous):previous-=pd.Timedelta(days=1)
            holidays=sum(t.dayofweek<5 and (t.month,t.day) in FIXED for t in pd.date_range(previous+pd.Timedelta(days=1),q-pd.Timedelta(days=1)))
            cache[date]=(q,(q-previous).days,holidays)
        rows.append(cache[date])
    return pd.DataFrame(rows,columns=['Q','L','U'])


@lru_cache(None)
def market(period,dates):
    raw=states.source({'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period])
    keys=pd.MultiIndex.from_product([sorted(raw.ticker.unique()),dates],names=['ticker','date']).to_frame(index=False)
    x=states.design(raw,keys);out={}
    for col in ('d1','d5','d22','down'):
        values=x[col].replace([np.inf,-np.inf],np.nan);g=values.groupby(x.date)
        out[col]=g.median().where(g.count().ge(12),.5 if col=='down' else 0.)
    return pd.DataFrame(out)


def forecasts(rows,h,n,events,prices):
    base=lead.status.forecast(rows,h,44,events,prices);p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=base.H44_W75
    cal=project(p.date,h);p[['Q','L','U']]=cal
    if n!=81:med=market(p.period_tag.iloc[0],tuple(sorted(p.date.unique()))).reindex(p.date).reset_index(drop=True)
    output={}
    for rule in RULES[n]:
        if n==81:x={'ALL':(p.L-1)/4,'WORK':p.U,'ROOT':np.sqrt(1+p.U)-1}[rule]
        else:
            scale=np.exp(med['d'+rule[1:]])
            x=p.U*(np.maximum(0,scale-1) if n==82 else scale*np.maximum(0,2*med.down-1))
        value=p.copy();value['X']=np.where(p.date.dt.dayofweek<5,x,0.)
        value[f'H{n}_{rule}']=p.baseline_reference+p.baseline*value.X;output[rule]=value
    return output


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
                for col in (name,'baseline','baseline_reference','X'):
                    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14)
                    maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
                for col in ('Q','L','U'):np.testing.assert_array_equal(p[col],saved[col])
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
    for n in list(map(int,sys.argv[1:])) or [81,82,83]:audit(n)

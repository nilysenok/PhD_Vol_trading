"""Independent anniversary-window message features and hierarchical ridge180–182."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked168',Path(__file__).with_name('krugi168_170.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
prev=old.prev;lead=old.lead;ROOT=old.ROOT;DATA=old.DATA;inputs=old.inputs
RULES={n:('P5','P22','P63') for n in (180,181,182)}
UNIVERSE=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')


def projected(date,h):
    day=pd.Timestamp(date)
    while day.dayofweek>=5:day-=pd.Timedelta(days=1)
    for _ in range(h):
        day+=pd.Timedelta(days=1)
        while day.dayofweek>=5:day+=pd.Timedelta(days=1)
    return day


def anniversary(day,years):
    try:return day.replace(year=day.year-years)
    except ValueError:return day.replace(year=day.year-years,day=28)


def peaks(known,targets,queries):
    known=pd.DatetimeIndex(known).sort_values();out=np.zeros(len(targets))
    if not len(known):return out
    end=known.searchsorted(queries,side='left')
    at=np.minimum(known.searchsorted(targets,side='left'),end)
    left=np.maximum(0,at-1);right=np.minimum(at,len(known)-1)
    lo=np.where(at>0,np.abs((known[left]-targets).days),np.inf)
    hi=np.where(at<end,np.abs((known[right]-targets).days),np.inf)
    delta=np.minimum(lo,hi);return np.where(delta<32,np.exp(-delta/7),0.)


def features(rows,messages,h,universe=UNIVERSE):
    assert len(universe)==17 and set(rows.ticker)<=set(universe) and set(messages.ticker)<=set(universe)
    dates=pd.DatetimeIndex(sorted(rows.date.unique()));Q=[projected(date,h) for date in dates]
    cube=np.zeros((len(dates),17,3,3));positions={ticker:i for i,ticker in enumerate(universe)}
    for j in range(3):
        targets=pd.DatetimeIndex([anniversary(day,j+1) for day in Q])
        for (ticker,kind),g in messages.groupby(['ticker','kind']):
            cube[:,positions[ticker],int(kind),j]=peaks(g.known,targets,dates)
    pos=dates.get_indexer(rows.date);paper=np.array([positions[t] for t in rows.ticker]);own=cube[pos,paper]
    peer=np.zeros(len(rows))
    for ticker,ix in rows.groupby('ticker').indices.items():
        mask=np.arange(17)!=positions[ticker]
        average=cube[:,mask,0,:].mean(axis=(1,2));peer[ix]=average[pos[ix]]
    return {180:own.max(axis=2),181:own.mean(axis=2),182:np.column_stack([own[:,0,0],own[:,0,1:].mean(axis=1),peer])}


@lru_cache(None)
def indicators(period,h):
    return features(old.old.old.support(period,h),old.feed(period),h)


def forecasts(rows,h,n,events,prices):
    prior=lead.status.forecast(rows,h,44,events,prices);p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=prior.H44_W75
    period=rows.period_tag.iloc[0];source=old.old.old.support(period,h)
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],source[['ticker','date','tp','rv']],check_exact=True)
    cols=['M','D','L','state','w','C','H152_P22'];p[cols]=source[cols].to_numpy()
    x=indicators(period,h)[n];p[['x1','x2','x3']]=x;out={}
    for rule in RULES[n]:
        value=p.copy();value['B'],b=old.old.regression(source,x,int(rule[1:]))
        value[['b1','b2','b3']]=b;value[f'H{n}_{rule}']=p.H152_P22*np.exp(value.B);out[rule]=value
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
                for col in (name,'baseline','baseline_reference','M','D','L','state','w','C','H152_P22','x1','x2','x3','B','b1','b2','b3'):
                    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14)
                    maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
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
    for n in list(map(int,sys.argv[1:])) or [180,181,182]:audit(n)

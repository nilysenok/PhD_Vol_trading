"""Independent currency/bond/equity intraday consensus pressure."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import datetime as dt
import hashlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
spec=importlib.util.spec_from_file_location('checked111',Path(__file__).with_name('krugi111_113.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
prev=old.prev;lead=old.lead;ROOT=old.ROOT;inputs=old.inputs
RULES={n:('N5','N22','N63') for n in (117,118,119)}
ENDS=old.ENDS;DIR=old.DIR.parents[1]/'02_external/candles_10m'
INSTRUMENTS=('CNYRUB_TOM','RGBI','IMOEX');MANIFEST=[]


def daily(raw):
    p=raw[['begin','end','close']].copy();p['begin']=pd.to_datetime(p['begin']);p['end']=pd.to_datetime(p['end'])
    assert not p.begin.duplicated().any(),'Duplicate source timestamp'
    assert p.end.ge(p.begin).all(),'Invalid bar interval'
    selected=p.begin.dt.time.ge(dt.time(10))&p.end.dt.time.lt(dt.time(18,30))&p.begin.dt.normalize().eq(p.end.dt.normalize())
    p=p.loc[selected].sort_values('begin');assert np.isfinite(p.close).all() and p.close.gt(0).all()
    p['date']=p.begin.dt.normalize();out=[]
    for date,g in p.groupby('date',sort=True):
        if len(g)>=10:out.append((date,float(np.log(g.close.iloc[-1]/np.median(g.close.iloc[:5])))))
    return pd.Series(dict(out),dtype=float).sort_index()


@lru_cache(None)
def histories(period):
    history={};end=ENDS[period]
    for instrument in INSTRUMENTS:
        path=DIR/f'{instrument}.parquet'
        raw=pq.read_table(path,columns=['begin','end','close'],filters=[('begin','>=','2014-01-01'),('begin','<',(pd.Timestamp(end)+pd.Timedelta(days=1)).strftime('%Y-%m-%d'))]).to_pandas()
        times=pd.to_datetime(raw.begin);assert times.ge('2014-01-01').all() and times.lt(pd.Timestamp(end)+pd.Timedelta(days=1)).all()
        history[instrument]=daily(raw)
        MANIFEST.append(dict(period=period,instrument=instrument,source=str(path),raw_rows=len(raw),daily_rows=len(history[instrument]),last=str(history[instrument].index.max()),sha256_normalized=hashlib.sha256(history[instrument].to_csv().encode()).hexdigest()))
    return history


def normalized(dates,history,N,sign):
    index=history.index;values=history.to_numpy();cache={};out=[]
    for date in dates:
        if date not in cache:
            pos=index.searchsorted(date,side='left');value=np.nan
            if pos<len(index) and index[pos]==date and pos>=N and (date-index[pos-1]).days<=7:
                rms=float(np.sqrt(np.mean(values[pos-N:pos]**2)))
                if rms>0:value=float(np.clip(sign*values[pos]/rms,-3,3))
            cache[date]=value
        out.append(cache[date])
    return np.asarray(out)


def consensus(values,n):
    if n==117:S=np.median(values,axis=1)
    elif n==118:S=np.maximum(0,values.min(axis=1))
    else:S=np.maximum(0,np.minimum(values[:,0],values[:,1])-np.maximum(0,values[:,2]))
    return np.where(np.isfinite(values).all(axis=1),np.exp(S/8),1.)


def forecasts(rows,h,n,events,prices):
    baseline=lead.status.forecast(rows,h,44,events,prices);p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=baseline.H44_W75
    period=rows.period_tag.iloc[0];p['P']=old.support(period,h);history=histories(period);out={}
    for rule in RULES[n]:
        N=int(rule[1:]);values=np.column_stack([normalized(p.date,history[instrument],N,1 if instrument=='CNYRUB_TOM' else -1) for instrument in INSTRUMENTS])
        multiplier=consensus(values,n);value=p.copy();value['M']=multiplier;value[f'H{n}_{rule}']=p.P*multiplier;out[rule]=value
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
    for n in list(map(int,sys.argv[1:])) or [117,118,119]:audit(n)
    pd.DataFrame(MANIFEST).to_csv(ROOT/'proverka/EXTERNAL117_INPUT_AUDIT.csv',index=False)

"""Independent stock-bar range, idiosyncratic and synchronous market risk."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import datetime as dt
import hashlib
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked105',Path(__file__).with_name('krugi105_107.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
prev=old.prev;lead=old.lead;ROOT=old.ROOT;inputs=old.inputs;states=old.composite.states
RULES={n:('N5','N22','N63') for n in (111,112,113)}
ENDS={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}
TICKERS=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
DIR=prev.PRICE.parents[5]/'moex_discovery/data/dataset_final/01_stocks/candles_10m'
MANIFEST=[]


def clean(raw,ticker):
    assert not raw.timestamp.duplicated().any(),'Duplicate ticker,timestamp'
    selected=raw.loc[raw.timestamp.dt.time.ge(dt.time(10))&raw.timestamp.dt.time.le(dt.time(18,20))].copy()
    prices=selected[['open','high','low','close']].to_numpy()
    assert np.isfinite(prices).all() and (prices>0).all(),'Invalid OHLC'
    assert selected.high.ge(selected.low).all(),'high below low; stop before evaluation'
    selected['ticker']=ticker;selected['date']=selected.timestamp.dt.normalize()
    selected['r']=np.log(selected.close/selected.open)
    selected['range']=np.log(selected.high/selected.low)**2/(4*np.log(2))
    return selected[['ticker','date','timestamp','r','range']]


def aggregate(bars):
    a=bars.groupby(['ticker','date'])['range'].agg(['sum','count'])
    rangeJ=a['sum'].where(a['count'].ge(24)&a['sum'].gt(0)).dropna()
    grouped=bars.groupby('timestamp').r
    med=grouped.median().where(grouped.count().ge(12)).dropna()
    centered=bars.merge(med.rename('med'),on='timestamp',how='inner',validate='many_to_one')
    centered['square']=(centered.r-centered.med)**2
    b=centered.groupby(['ticker','date']).square.agg(['sum','count'])
    idioJ=b['sum'].where(b['count'].ge(24)&b['sum'].gt(0)).dropna()
    market=pd.DataFrame({'date':med.index.normalize(),'square':med.to_numpy()**2})
    c=market.groupby('date').square.agg(['sum','count'])
    marketJ=c['sum'].where(c['count'].ge(24)&c['sum'].gt(0)).dropna()
    return {111:rangeJ,112:idioJ,113:marketJ}


@lru_cache(None)
def indicators(period):
    blocks=[];end=pd.Timestamp(ENDS[period])+pd.Timedelta(days=1)
    for ticker in TICKERS:
        path=DIR/f'{ticker}.parquet'
        raw=pd.read_parquet(path,columns=['timestamp','open','high','low','close'],filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),('timestamp','<',end)])
        assert raw.timestamp.lt(end).all() and raw.timestamp.ge('2014-01-01').all()
        selected=clean(raw,ticker);blocks.append(selected)
        MANIFEST.append(dict(period=period,ticker=ticker,source=str(path),raw_rows=len(raw),selected_rows=len(selected),last=str(selected.timestamp.max()),sha256_normalized=hashlib.sha256(pd.util.hash_pandas_object(selected,index=False).to_numpy().tobytes()).hexdigest()))
    return aggregate(pd.concat(blocks,ignore_index=True))


def relative(dates,tickers,J,N,market=False):
    query=pd.DatetimeIndex(dates);tickers=np.asarray(tickers);result=np.full(len(query),np.nan)
    groups=[('market',np.arange(len(query)),J)] if market else [(ticker,np.flatnonzero(tickers==ticker),g.droplevel('ticker')) for ticker,g in J.groupby(level='ticker')]
    for ticker,rows,history in groups:
        history=history.sort_index();values=history.to_numpy()
        selected=query[rows];unique,reverse=np.unique(selected.to_numpy(),return_inverse=True);pos=history.index.searchsorted(unique,side='left')
        out=np.full(len(unique),np.nan)
        for i,k in enumerate(pos):
            if k>=N and k<len(history) and history.index[k].to_datetime64()==unique[i]:out[i]=values[k]/np.median(values[k-N:k])
        result[rows]=out[reverse]
    return result


@lru_cache(None)
def support(period,h):
    p=prev.source(period,h).assign(period_tag=period);events,prices=inputs();forecasts=[]
    for n in (105,106,107):
        for rule,frame in old.forecasts(p,h,n,events,prices).items():forecasts.append(frame[f'H{n}_{rule}'].to_numpy())
    return np.mean(forecasts,axis=0)


@lru_cache(None)
def reference(period,dates):
    raw=states.source(ENDS[period]);keys=pd.MultiIndex.from_product([TICKERS,dates],names=['ticker','date']).to_frame(index=False)
    x=states.design(raw,keys);x['d5']=x.d5.where(np.isfinite(x.d5));by=x.groupby('date').d5
    return x.set_index(['ticker','date']).d5,by.median().where(by.count().ge(12))


def forecasts(rows,h,n,events,prices):
    baseline=lead.status.forecast(rows,h,44,events,prices);p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=baseline.H44_W75
    period=rows.period_tag.iloc[0];p['P']=support(period,h)
    own,market=reference(period,tuple(sorted(p.date.unique())))
    z=np.exp(p.date.map(market).to_numpy()) if n==113 else np.exp(own.reindex(pd.MultiIndex.from_frame(p[['ticker','date']])).to_numpy())
    p['Z']=z;J=indicators(period)[n];out={}
    for rule in RULES[n]:
        X=relative(p.date,p.ticker,J,int(rule[1:]),n==113)
        M=np.clip(X/z,.25,4)**.25;M=np.where(np.isnan(M),1.,M)
        value=p.copy();value['X']=X;value['M']=M;value[f'H{n}_{rule}']=p.P*M;out[rule]=value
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
                for col in (name,'baseline','baseline_reference','P','M','X','Z'):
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
    for n in list(map(int,sys.argv[1:])) or [111,112,113]:audit(n)
    pd.DataFrame(MANIFEST).to_csv(ROOT/'proverka/BAR111_INPUT_AUDIT.csv',index=False)

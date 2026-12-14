"""Independent late-session activity and cross-sectional centering141–143."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import datetime as dt
import hashlib
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked135',Path(__file__).with_name('krugi135_137.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
spec=importlib.util.spec_from_file_location('checked111',Path(__file__).with_name('krugi111_113.py'))
bars=importlib.util.module_from_spec(spec);spec.loader.exec_module(bars)
prev=old.prev;lead=old.lead;ROOT=old.ROOT;inputs=old.inputs
RULES={n:('N5','N22','N63') for n in (141,142,143)}
ENDS=bars.ENDS;MANIFEST=[]


def daily(raw,ticker):
    p=bars.clean(raw,ticker).merge(raw[['timestamp','close','volume']],on='timestamp',validate='one_to_one')
    assert np.isfinite(p.volume).all() and p.volume.ge(0).all(),'Invalid volume'
    p['u']=p.close*p.volume;assert np.isfinite(p.u).all()
    p['late']=p.timestamp.dt.time.ge(dt.time(17,30));rows=[]
    for date,g in p.groupby('date',sort=True):
        late=g.loc[g.late];turnover=float(g.u.sum());endturnover=float(late.u.sum())
        if len(g)<24 or len(late)<4 or turnover<=0 or endturnover<=0:continue
        values=[endturnover/turnover,abs(float(np.sum(late.u*late.r)))/endturnover,float(np.sum(abs(late.r)))/endturnover]
        rows.append((ticker,date,*[v if np.isfinite(v) and v>0 else np.nan for v in values]))
    return pd.DataFrame(rows,columns=['ticker','date',141,142,143]).set_index(['ticker','date'])


@lru_cache(None)
def indicators(period):
    frames=[]
    for ticker in bars.TICKERS:
        path=bars.DIR/f'{ticker}.parquet'
        raw=pd.read_parquet(path,columns=['timestamp','open','high','low','close','volume'],filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),('timestamp','<',pd.Timestamp(ENDS[period])+pd.Timedelta(days=1))])
        J=daily(raw,ticker);frames.append(J)
        MANIFEST.append(dict(period=period,ticker=ticker,source=str(path),raw_rows=len(raw),daily_rows=len(J),sha256_normalized=hashlib.sha256(J.to_csv().encode()).hexdigest()))
    return pd.concat(frames).sort_index()


def centered(J,N):
    pieces=[]
    for ticker,g in J.dropna().groupby(level='ticker'):
        values=g.to_numpy();x=np.full(len(values),np.nan)
        for i in range(N,len(values)):x[i]=np.log(values[i]/np.median(values[i-N:i]))
        pieces.append(pd.Series(x,index=g.index))
    if not pieces:return pd.Series(dtype=float)
    x=pd.concat(pieces);x=x.where(np.isfinite(x));group=x.groupby(level='date');median=group.median().where(group.count().ge(12))
    market=x.index.get_level_values('date').map(median).to_numpy()
    return pd.Series(np.clip(x.to_numpy()-market,0,np.log(4)),index=x.index).fillna(0.)


def forecasts(rows,h,n,events,prices):
    prior=lead.status.forecast(rows,h,44,events,prices);p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=prior.H44_W75
    period=rows.period_tag.iloc[0];support=old.support(period,h)
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],support[['ticker','date','tp','rv']],check_exact=True)
    p[['M','D','L']]=support[['M','D','L']].to_numpy();J=indicators(period)[n];keys=pd.MultiIndex.from_frame(p[['ticker','date']]);out={}
    for rule in RULES[n]:
        Z=centered(J,int(rule[1:])).reindex(keys).fillna(0.).to_numpy();value=p.copy();value['Z']=Z
        value[f'H{n}_{rule}']=p.L*p.M*np.exp(Z/8)+p.D;out[rule]=value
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
                for col in (name,'baseline','baseline_reference','M','D','L','Z'):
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
    for n in list(map(int,sys.argv[1:])) or [141,142,143]:audit(n)
    pd.DataFrame(MANIFEST).to_csv(ROOT/'proverka/BAR141_INPUT_AUDIT.csv',index=False)

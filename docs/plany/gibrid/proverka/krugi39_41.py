"""Independent known-recommendation forecasts; NumPy weekday calendar."""
from pathlib import Path
import importlib.util
import hashlib
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('ext',Path(__file__).with_name('krug36_38_extended_audit.py'))
ext=importlib.util.module_from_spec(spec);spec.loader.exec_module(ext)
a=ext.a
RULES={39:('S','L','H'),40:('U','T','W'),41:('C05','C10','C15')}
ROOT=Path('docs/plany/gibrid')
PRICE=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet')


def inputs():
    cols=['stupen','v_rasshirennom','ticker','rek_publ','rek_izvestna_s','rek_dps','rek_reestr','ishod_izvesten_s']
    e=pd.read_csv(ROOT/'krug_19/REKOMENDACII_AB.csv',usecols=cols)
    e=e.loc[e.stupen.eq('vtoroj')&e.v_rasshirennom.eq('да')].copy()
    e=e.rename(columns={'rek_publ':'published','rek_izvestna_s':'known','rek_dps':'dps','rek_reestr':'record','ishod_izvesten_s':'stop'})
    e.stop=e.stop.replace('не подтверждён','2200-01-01')
    for col in ('published','known','record','stop'):e[col]=pd.to_datetime(e[col])
    assert len(e)==80 and e.published.le(e.known).all()
    assert e.loc[e.ticker.eq('VTBR')&e.known.dt.year.eq(2021),'dps'].tolist()==[7.]
    e['E1']=pd.to_datetime(np.busday_offset(e.record.to_numpy(dtype='datetime64[D]'),0,roll='backward'))
    e['E2']=pd.to_datetime(np.busday_offset(e.E1.to_numpy(dtype='datetime64[D]'),-1))
    price=pd.read_parquet(PRICE,columns=['ticker','date','close'],filters=[('date','<=',pd.Timestamp('2026-02-03'))])
    assert price.date.max()<=pd.Timestamp('2026-02-03')
    return e,price


def forecast(p,h,n,events,prices):
    p=p.reset_index(drop=True).copy();close=np.full(len(p),np.nan);observed=np.full(len(p),np.datetime64('NaT'),dtype='datetime64[ns]')
    for ticker,g in p.groupby('ticker',sort=False):
        hist=prices.loc[prices.ticker.eq(ticker)].sort_values('date')
        j=hist.date.searchsorted(g.date,side='left')-1;valid=j>=0
        close[g.index[valid]]=hist.close.to_numpy()[j[valid]]
        observed[g.index[valid]]=hist.date.to_numpy()[j[valid]]
    dates=p.date.to_numpy(dtype='datetime64[D]')
    q=np.busday_offset(dates,h,roll='backward')
    base=((p.f_harj if n==41 else p.A)+p.B).to_numpy()/2
    adds={r:np.zeros(len(p)) for r in RULES[n]}
    for ev in events.itertuples():
        active=p.ticker.eq(ev.ticker)&p.date.ge(ev.known)&p.date.lt(ev.stop)
        if not active.any():continue
        assert np.isfinite(close[active]).all()
        y=np.zeros(len(p));y[active]=ev.dps/close[active]
        assert ((y>=0)&(y<1)).all()
        record=np.busday_offset(np.datetime64(ev.record.date()),0,roll='backward')
        exdate=np.where(dates<np.datetime64('2023-07-31'),np.busday_offset(record,-1),record)
        kernels={'S':[(0,1)],'L':[(0,1)],'H':[(0,.5)]} if n==39 else ({'U':[(-1,1/3),(0,1/3),(1,1/3)],'T':[(-1,.25),(0,.5),(1,.25)],'W':[(j,.2) for j in range(-2,3)]} if n==40 else {'C05':[(0,.5)],'C10':[(0,1)],'C15':[(0,1.5)]})
        for rule,kernel in kernels.items():
            value=(-np.log1p(-y))**2 if n==39 and rule=='L' else y*y
            for offset,weight in kernel:
                hit=active.to_numpy()&(q==np.busday_offset(exdate,offset))
                adds[rule][hit]+=weight*value[hit]
    p['price']=close;p['price_date']=observed;p['projected_date']=pd.to_datetime(q);p['baseline']=base
    for rule in adds:p['add_'+rule]=adds[rule];p[f'H{n}_{rule}']=base+adds[rule]
    return p


def source(period,h):
    if period!='extended':return a.inputs(period,h)
    p=pd.read_parquet(Path('data/regen/gl3v_gibrid/krug_37')/f'H37_U_extended_h{h}.parquet')
    harj=pd.concat([a.a.load('full',h),ext.future(h)],ignore_index=True)
    return p.merge(harj[['ticker','date','f_harj']],on=['ticker','date'],validate='one_to_one')


def audit(n):
    events,prices=inputs();root=ROOT/f'krug_{n}';data=Path('data/regen/gl3v_gibrid')/f'krug_{n}'
    manifest=pd.read_csv(root/'MANIFEST.csv')
    for i,frame in enumerate([events,prices.sort_values(['ticker','date'])]):
        assert hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()==manifest.sha256.iloc[i]
    rez=pd.read_csv(root/'REZ.csv').set_index(['h','period','pravilo'])
    dm=pd.read_csv(root/'ZNACH.csv').set_index(['h','period','pravilo'])
    err=pd.read_csv(root/'RMSE_MAE.csv').set_index(['h','period','pravilo'])
    cover=pd.read_csv(root/'COVERAGE.csv').set_index(['h','period','pravilo'])
    papers=pd.read_csv(root/'PO_BUMAGAM.csv').set_index(['h','period','pravilo','ticker'])
    annual=pd.read_csv(root/'PO_GODAM.csv').set_index(['h','period','pravilo','year'])
    pvalues={};checked=0;maximum=0.
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            raw=source(period,h);p=forecast(raw,h,n,events,prices)
            for rule in RULES[n]:
                name=f'H{n}_{rule}';saved=pd.read_parquet(data/f'{name}_{period}_h{h}.parquet')
                for col in (name,'baseline','price',f'add_{rule}'):
                    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14)
                    maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
                np.testing.assert_array_equal(p.price_date,saved.price_date)
                np.testing.assert_array_equal(p.projected_date,saved.projected_date)
                assert cover.loc[(h,period,name),'events']==80
                assert cover.loc[(h,period,name),'changed']==p[f'add_{rule}'].gt(0).sum()
                for label,g in [(period,p)]+([('full_bez2022',p.loc[p.date.dt.year.ne(2022)])] if period=='full' else []):
                    key=(h,label,name)
                    np.testing.assert_allclose(a.old.qlike(g,name),rez.loc[key,'m17'],rtol=1e-12,atol=1e-14)
                    np.testing.assert_allclose(a.old.qlike(g,name)-a.old.qlike(g,'baseline'),rez.loc[key,'delta'],rtol=1e-10,atol=1e-14)
                    pvalues[key]=a.old.pvalue(g,name,h)
                    np.testing.assert_allclose(pvalues[key],dm.loc[key,'p2'],rtol=1e-10,atol=1e-14)
                    np.testing.assert_allclose([np.sqrt(np.mean((g[name]-g.rv)**2)),np.mean(abs(g[name]-g.rv))],err.loc[key,['rmse','mae']],rtol=1e-12,atol=1e-14)
                for ticker,g in p.groupby('ticker'):np.testing.assert_allclose(a.old.qlike(g,name),papers.loc[(h,period,name,ticker),'qlike'],rtol=1e-12,atol=1e-14)
                for year,g in p.groupby(p.date.dt.year):np.testing.assert_allclose(a.old.qlike(g,name),annual.loc[(h,period,name,year),'m17'],rtol=1e-12,atol=1e-14)
    for rule in RULES[n]:
        name=f'H{n}_{rule}'
        for periods,col in [(['full'],'p2_holm3'),(['extended'],'p2_holm3'),(['full','T2019','full_bez2022'],'p2_holm9')]:
            keys=[(h,p,name) for p in periods for h in (1,5,22)]
            np.testing.assert_allclose(a.old.holm([pvalues[k] for k in keys]),[dm.loc[k,col] for k in keys],rtol=1e-10,atol=1e-14)
    print(n,checked,'forecast/input/addition comparisons; maximum',maximum,'QLIKE/DM/Holm/metrics/coverage: PASS')


if __name__=='__main__':
    import sys
    for n in list(map(int,sys.argv[1:])) or [39,40,41]:audit(n)

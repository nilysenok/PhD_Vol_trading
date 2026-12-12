"""Independent status release and past approval probabilities, K45–47."""
from pathlib import Path
import importlib.util
import hashlib
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('prev',Path(__file__).with_name('krugi39_41.py'))
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
RULES={42:('S','L','H'),43:('G','T','F'),44:('W50','W67','W75')}


def inputs():
    events,prices=prev.inputs()
    status=pd.read_csv(prev.ROOT/'krug_19/REKOMENDACII_AB.csv',usecols=['ishod'])
    events['status']=status.loc[events.index,'ishod']
    assert events.status.isin(['утверждена','otkloneno','pereneseno','utverzhdeno_inache']).all()
    assert events.published.le(events.stop).all() and events.known.le(events.stop).all()
    return events,prices


def forecast(rows,h,n,events,prices):
    p=prev.forecast(rows,h,39,events.iloc[:0],prices)
    q=p.projected_date.to_numpy(dtype='datetime64[D]');dates=p.date.to_numpy(dtype='datetime64[D]')
    additions={rule:np.zeros(len(p)) for rule in RULES[n]}
    common_n=np.zeros(len(p));common_s=np.zeros(len(p))
    local_n={t:np.zeros(len(p)) for t in p.ticker.unique()};local_s={t:np.zeros(len(p)) for t in p.ticker.unique()}
    for ev in events.itertuples():
        available=(p.date.ge(ev.stop)&p.date.ge(ev.published)).to_numpy()
        success=ev.status=='утверждена'
        common_n+=available;common_s+=available*success
        if ev.ticker in local_n:
            local_n[ev.ticker]+=available;local_s[ev.ticker]+=available*success
    for ev in events.itertuples():
        active=(p.ticker.eq(ev.ticker)&p.date.ge(ev.known)).to_numpy()
        if not active.any():continue
        assert np.isfinite(p.price[active]).all()
        y=np.zeros(len(p));y[active]=ev.dps/p.price.to_numpy()[active]
        assert ((y>=0)&(y<1)).all()
        record=np.busday_offset(np.datetime64(ev.record.date()),0,roll='backward')
        exdate=np.where(dates<np.datetime64('2023-07-31'),np.busday_offset(record,-1),record)
        hit=active&(q==exdate);known=p.date.ge(ev.stop).to_numpy();success=float(ev.status=='утверждена')
        for rule in RULES[n]:
            value=(-np.log1p(-y))**2 if n==42 and rule=='L' else y*y*(.5 if n==42 and rule=='H' else 1)
            if n==42:weight=known*success
            elif n==43:
                before={'G':(common_s+1)/(common_n+2),'T':(local_s[ev.ticker]+1)/(local_n[ev.ticker]+2),'F':np.ones(len(p))}[rule]
                weight=np.where(known,success,before)
            else:weight=np.where(known,success,1.)
            additions[rule][hit]+=(weight*value)[hit]
    p['baseline']=(p.A+p.B)/2 if n!=44 else (p.f_harj+p.B)/2
    for rule in RULES[n]:
        if n==44:
            w={'W50':.5,'W67':2/3,'W75':.75}[rule];base=(1-w)*p.f_harj+w*p.B
        else:base=p.baseline
        p[f'add_{rule}']=additions[rule];p[f'H{n}_{rule}']=base+additions[rule]
    return p


def audit(n):
    events,prices=inputs();root=prev.ROOT/f'krug_{n}';data=Path('data/regen/gl3v_gibrid')/f'krug_{n}'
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
            raw=prev.source(period,h);p=forecast(raw,h,n,events,prices)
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
                    np.testing.assert_allclose(prev.a.old.qlike(g,name),rez.loc[key,'m17'],rtol=1e-12,atol=1e-14)
                    np.testing.assert_allclose(prev.a.old.qlike(g,name)-prev.a.old.qlike(g,'baseline'),rez.loc[key,'delta'],rtol=1e-10,atol=1e-14)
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
    print(n,checked,'forecast/input/addition comparisons; maximum',maximum,'QLIKE/DM/Holm/metrics/coverage: PASS')


if __name__=='__main__':
    import sys
    for n in list(map(int,sys.argv[1:])) or [42,43,44]:audit(n)

"""Independent past close-return variance floors and gate summary audit."""
from pathlib import Path
import importlib.util
import hashlib
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('lead',Path(__file__).with_name('krugi45_47.py'))
lead=importlib.util.module_from_spec(spec);spec.loader.exec_module(lead)
prev=lead.prev;ROOT=prev.ROOT
RULES={55:('N5','N10','N22'),56:('N5','N10','N22')}
TICKERS=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')


def inputs():return lead.inputs()


def normalize(prices):
    p=prices.sort_values(['ticker','date']).reset_index(drop=True).copy()
    record=pd.read_csv('data/corporate_actions.csv')
    applied=record.loc[record.status.eq('applied')]
    assert len(applied)==1 and applied.iloc[0].ticker=='IRAO' and applied.iloc[0].factor==100 and applied.iloc[0].date=='2015-01-20'
    p.loc[p.ticker.eq('IRAO')&p.date.lt('2015-01-20'),'close']*=100
    return p


def history(prices,window,n):
    p=normalize(prices);out=[]
    for ticker,g in p.groupby('ticker',sort=False):
        returns=np.diff(np.log(g.close.to_numpy()));risk=np.full(len(g),np.nan)
        if len(returns)>=window:
            block=np.lib.stride_tricks.sliding_window_view(returns,window)
            if n==55:value=2*np.mean(np.minimum(block,0)**2,axis=1)
            else:value=np.mean(np.sort(block*block,axis=1)[:,:-1],axis=1)
            risk[window:]=value
        out.append(g[['ticker','date']].assign(risk_floor=risk))
    return pd.concat(out,ignore_index=True) if out else pd.DataFrame(columns=['ticker','date','risk_floor'])


def align(rows,hist):
    values=np.full(len(rows),np.nan);dates=np.full(len(rows),np.datetime64('NaT'),dtype='datetime64[ns]')
    for ticker,g in rows.groupby('ticker',sort=False):
        past=hist.loc[hist.ticker.eq(ticker)].sort_values('date')
        j=past.date.searchsorted(g.date,side='left')-1;valid=j>=0
        values[g.index[valid]]=past.risk_floor.to_numpy()[j[valid]]
        dates[g.index[valid]]=past.date.to_numpy()[j[valid]]
    return pd.DataFrame({'risk_floor':values,'risk_date':dates})


def floors(rows,prices,window,n):
    hist=history(prices,window,n)
    if n==56:return align(rows,hist)
    queries=pd.MultiIndex.from_product([TICKERS,sorted(rows.date.unique())],names=['ticker','date']).to_frame(index=False)
    aligned=align(queries,hist);grid=queries.assign(value=aligned.risk_floor,known_date=aligned.risk_date)
    records=[]
    for date,g in grid.groupby('date'):
        finite=g.value[np.isfinite(g.value)]
        records.append(dict(date=date,risk_floor=float(np.median(finite)) if len(finite)>=12 else np.nan,risk_date=g.known_date.max()))
    return rows[['date']].merge(pd.DataFrame(records),on='date',validate='many_to_one',how='left')


def forecast(rows,h,n,events,prices):
    p=rows.reset_index(drop=True).copy();prior=lead.status.forecast(p,h,44,events,prices)
    base=(.25*p.f_harj+.75*p.B).to_numpy();term=prior.add_W75.to_numpy()
    p['baseline']=base;p['baseline_reference']=base+term
    p['price']=prior.price;p['price_date']=prior.price_date;p['projected_date']=prior.projected_date
    for rule in RULES[n]:
        risk=floors(p,prices,int(rule[1:]),n);value=risk.risk_floor.to_numpy()
        p['risk_floor_'+rule]=value;p['risk_date_'+rule]=risk.risk_date
        p['add_'+rule]=term;p[f'H{n}_{rule}']=np.where(np.isfinite(value),np.maximum(base,value),base)+term
    return p


def audit(n):
    events,prices=inputs();root=ROOT/f'krug_{n}';data=Path('data/regen/gl3v_gibrid')/f'krug_{n}'
    manifest=pd.read_csv(root/'MANIFEST.csv')
    for i,frame in enumerate([events,prices.sort_values(['ticker','date'])]):
        assert hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()==manifest.sha256.iloc[i]
    corp=pd.read_csv('data/corporate_actions.csv',usecols=['ticker','date','factor','status'])
    corp=corp.loc[corp.status.isin(['applied','provider_adjusted'])].sort_values(['ticker','date']).reset_index(drop=True)
    cm=pd.read_csv(root/'CORPORATE_MANIFEST.csv')
    pd.testing.assert_frame_equal(corp,cm[corp.columns],check_dtype=False)
    assert cm.sha256_normalized.eq(hashlib.sha256(corp.to_csv(index=False).encode()).hexdigest()).all()
    rez=pd.read_csv(root/'REZ.csv').set_index(['h','period','pravilo'])
    dm=pd.read_csv(root/'ZNACH.csv').set_index(['h','period','pravilo'])
    err=pd.read_csv(root/'RMSE_MAE.csv').set_index(['h','period','pravilo'])
    cover=pd.read_csv(root/'COVERAGE.csv').set_index(['h','period','pravilo'])
    papers=pd.read_csv(root/'PO_BUMAGAM.csv').set_index(['h','period','pravilo','ticker'])
    annual=pd.read_csv(root/'PO_GODAM.csv').set_index(['h','period','pravilo','year'])
    pvalues={};checked=0;maximum=0.
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            raw=prev.source(period,h).assign(period_tag=period);p=forecast(raw,h,n,events,prices)
            for rule in RULES[n]:
                name=f'H{n}_{rule}';saved=pd.read_parquet(data/f'{name}_{period}_h{h}.parquet')
                for col in (name,'baseline','baseline_reference','price',f'add_{rule}'):
                    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14)
                    maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
                np.testing.assert_array_equal(p.price_date,saved.price_date)
                np.testing.assert_array_equal(p.projected_date,saved.projected_date)
                np.testing.assert_array_equal(p['risk_date_'+rule],saved['risk_date_'+rule])
                np.testing.assert_allclose(p['risk_floor_'+rule],saved['risk_floor_'+rule],rtol=1e-10,atol=1e-13)
                assert p['risk_date_'+rule].dropna().lt(p.loc[p['risk_date_'+rule].notna(),'date']).all()
                assert cover.loc[(h,period,name),'risk_history_rows']==p['risk_floor_'+rule].notna().sum()
                assert cover.loc[(h,period,name),'floor_active']==p['risk_floor_'+rule].gt(p.baseline).sum()
                assert cover.loc[(h,period,name),'events']==80
                assert cover.loc[(h,period,name),'changed']==p[f'add_{rule}'].gt(0).sum()
                for label,g in [(period,p)]+([('full_bez2022',p.loc[p.date.dt.year.ne(2022)])] if period=='full' else []):
                    key=(h,label,name)
                    np.testing.assert_allclose(prev.a.old.qlike(g,name),rez.loc[key,'m17'],rtol=1e-12,atol=1e-14)
                    np.testing.assert_allclose(prev.a.old.qlike(g,name)-prev.a.old.qlike(g,'baseline'),rez.loc[key,'delta'],rtol=1e-10,atol=1e-14)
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


def audit_units():
    p=pd.read_parquet(prev.PRICE,columns=['ticker','date','rv','close'],filters=[('date','<=',pd.Timestamp('2016-12-31'))]).sort_values(['ticker','date'])
    table=pd.read_csv(ROOT/'krug_55/UNITS.csv').set_index('ticker')
    for ticker,g in p.groupby('ticker'):
        returns=np.log(g.close/g.close.shift())
        expected=[len(g),g.rv.median(),np.median(returns.dropna()**2),returns.abs().max()]
        np.testing.assert_allclose(expected,table.loc[ticker,['n','median_rv','median_r2','max_abs_log_return']].astype(float),rtol=1e-12,atol=1e-13)
        assert g.date.min().strftime('%Y-%m-%d')==table.loc[ticker,'first_date']
        assert g.date.max().strftime('%Y-%m-%d')==table.loc[ticker,'last_date']
    print('UNITS before2017:17assets x4statistics and dates PASS')


def audit_gates():
    published=pd.read_csv(ROOT/'PLANKI_G004.csv')
    closed=pd.read_csv(ROOT/'paket/G28/POPARNO.csv')
    closed=closed.loc[closed.protiv.isin(['HAR-J','XGBoost','LightGBM'])]
    keys=[(period,h) for period in ('full','T2019') for h in (1,5,22)]
    best=[closed.loc[closed.period.eq(period)&closed.h.eq(h),'m17_protiv'].min() for period,h in keys]
    goal=np.array([.292,.469,.678,.207,.293,.310]);results=[]
    rounds=list(range(36,54))+[55,56]
    for number in rounds:
        scores=pd.read_csv(ROOT/f'krug_{number}/REZ.csv')
        tests=pd.read_csv(ROOT/f'krug_{number}/DM_BENCHMARKS.csv')
        for rule in sorted(scores.pravilo.unique()):
            selected=scores.loc[scores.pravilo.eq(rule)].set_index(['period','h'])
            assert not selected.index.duplicated().any()
            values=np.array([selected.loc[key,'m17'] for key in keys])
            t=tests.loc[tests.pravilo.eq(rule)&tests.benchmark.eq('harj')&tests.period.eq('full')].set_index('h')
            assert set(t.index)=={1,5,22} and len(t)==3
            targets=int(np.sum(values<=goal));beats=int(np.sum(values<best))
            results.append(dict(round=number,rule=rule,beats_best=beats,targets=targets,level0=beats==6,level1=bool(np.all(values[:3]<=[.3,.6,.7])),level2=bool(t.p2.lt(.01).all() and t.mean_d.gt(0).all()),level3=targets==6))
    expected=pd.DataFrame(results)
    pd.testing.assert_frame_equal(published,expected,check_dtype=False)
    assert len(expected)==58
    print('Independent gates:',expected[['level0','level1','level2','level3']].sum().to_dict(),';58 published fixed rules:PASS')


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--gates']:audit_gates()
    elif sys.argv[1:]==['--units']:audit_units()
    else:
        for n in list(map(int,sys.argv[1:])) or [55,56]:audit(n)

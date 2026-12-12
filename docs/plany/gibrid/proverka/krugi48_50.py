"""Independent strict stress switches on current raw horizon forecasts."""
from pathlib import Path
import importlib.util
import hashlib
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('lead',Path(__file__).with_name('krugi45_47.py'))
lead=importlib.util.module_from_spec(spec);spec.loader.exec_module(lead)
prev=lead.prev
RULES={48:('R125','R150','R200'),49:('B50','B75','B90'),50:('A05','A10','A20')}
ROOT=prev.ROOT


def inputs():return lead.inputs()


def forecast(rows,h,n,events,prices,sources=None):
    p=rows.reset_index(drop=True).copy();period=p.period_tag.iloc[0]
    prior=lead.status.forecast(p,h,44,events,prices)
    term=prior.add_W75.to_numpy();base=(.25*p.f_harj+.75*p.B).to_numpy()
    p['price']=prior.price;p['price_date']=prior.price_date;p['projected_date']=prior.projected_date
    p['baseline']=base
    estimates={r:base.copy() for r in RULES[n]}
    if h==22:
        get=lambda hh,only=False:lead.raw(period,hh,only) if sources is None else sources[hh,only]
        if n in (48,49):
            short=p[['ticker','date']].merge(get(5)[['ticker','date','short']],on=['ticker','date'],how='left',validate='one_to_one').short
            assert short.notna().all();five=short.to_numpy()
        if n==48:
            for rule,threshold in [('R125',1.25),('R150',1.5),('R200',2)]:estimates[rule]=np.where(five/base>threshold,five,base)
        else:
            market=get(5,True).merge(get(22,True),on=['ticker','date'],how='inner',suffixes=('_5','_22'),validate='one_to_one')
            daily={}
            for date,g in market.groupby('date'):
                if len(g)>=12:
                    daily[date]=np.mean(g.harj_5>g.harj_22) if n==49 else np.median(np.log(g.harj_5/g.harj_22))
            assert p.date.isin(daily).all();value=p.date.map(daily).to_numpy()
            if n==49:
                for rule,threshold in [('B50',.5),('B75',.75),('B90',.9)]:estimates[rule]=np.where(value>threshold,np.maximum(five,base),base)
            else:
                for rule,alpha in [('A05',.5),('A10',1),('A20',2)]:estimates[rule]=base*np.exp(np.minimum(np.log(2),alpha*np.maximum(0,value-np.log(1.5))))
    for rule in RULES[n]:p['add_'+rule]=term;p[f'H{n}_{rule}']=estimates[rule]+term
    p['baseline_reference']=base+term
    return p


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
            raw=prev.source(period,h).assign(period_tag=period);p=forecast(raw,h,n,events,prices)
            for rule in RULES[n]:
                name=f'H{n}_{rule}';saved=pd.read_parquet(data/f'{name}_{period}_h{h}.parquet')
                for col in (name,'baseline','baseline_reference','price',f'add_{rule}'):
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
    for n in list(map(int,sys.argv[1:])) or [48,49,50]:audit(n)

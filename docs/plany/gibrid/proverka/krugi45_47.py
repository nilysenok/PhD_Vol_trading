"""Independent cross-horizon transfer from unfiltered raw forecasts."""
from pathlib import Path
import importlib.util
import hashlib
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('status',Path(__file__).with_name('krugi42_44.py'))
status=importlib.util.module_from_spec(spec);spec.loader.exec_module(status)
prev=status.prev
RULES={45:('T22','T63','T252'),46:('EXP','INV','SQUARED'),47:('C05','C10','C20')}
ROOT=prev.ROOT


def inputs():return status.inputs()


def raw(period,h,only=False):
    parts=['full','Y2026'] if period=='extended' else [period];rows=[]
    for tag in parts:
        filters=[('date','>=',pd.Timestamp('2019-01-01')),('date','<',pd.Timestamp('2020-01-01'))] if tag=='T2019' else None
        root=prev.a.a.SOURCE.parent/('ryady_2026' if tag=='Y2026' else 'ryady')
        path=root/f'HARJ_{prev.a.a.NAMES[1]}_{"" if tag=="full" else tag+"_"}h{h}.parquet'
        p=pd.read_parquet(path,columns=['ticker','date','f'],filters=filters).rename(columns={'f':'harj'})
        if not only:
            root=prev.a.LG/'data/regen/gl3v_lgbm/nh/ryady';root=root/'ryady_2026' if tag=='Y2026' else root
            lg=pd.read_parquet(root/f'LGBM_NH_{tag}_h{h}.parquet',columns=['ticker','date','f'],filters=filters).rename(columns={'f':'lg'})
            p=p.merge(lg,on=['ticker','date'],how='outer',validate='one_to_one')
            assert p[['harj','lg']].notna().all().all()
            p['short']=.25*p.harj+.75*p.lg
        rows.append(p)
    p=pd.concat(rows,ignore_index=True);assert not p.duplicated(['ticker','date']).any()
    return p


def forecast(rows,h,n,events,prices,sources=None):
    p=rows.reset_index(drop=True).copy();period=p.period_tag.iloc[0]
    prior=status.forecast(p,h,44,events,prices)
    term=prior.add_W75.to_numpy();base=.25*p.f_harj+.75*p.B
    p['price']=prior.price;p['price_date']=prior.price_date;p['projected_date']=prior.projected_date;p['baseline']=base
    estimate={rule:base.to_numpy().copy() for rule in RULES[n]}
    if h==22:
        get=lambda hh,only=False:raw(period,hh,only) if sources is None else sources[hh,only]
        if n in (45,46):
            five=p[['ticker','date']].merge(get(5)[['ticker','date','short']],on=['ticker','date'],how='left',validate='one_to_one').short
            assert five.notna().all()
            if n==45:weights={rule:np.exp(-17/tau) for rule,tau in [('T22',22),('T63',63),('T252',252)]}
            else:
                one=p[['ticker','date']].merge(get(1)[['ticker','date','short']],on=['ticker','date'],how='left',validate='one_to_one').short
                assert one.notna().all();difference=abs(np.log(one/five))
                weights={'EXP':np.exp(-difference),'INV':1/(1+difference),'SQUARED':np.exp(-difference*difference)}
            for rule,w in weights.items():estimate[rule]=np.exp(w*np.log(five)+(1-w)*np.log(base)).to_numpy()
        else:
            market=get(5,True).merge(get(22,True),on=['ticker','date'],how='inner',suffixes=('_5','_22'),validate='one_to_one')
            market['ratio']=np.log(market.harj_5/market.harj_22)
            daily={date:np.median(g.ratio) for date,g in market.groupby('date') if len(g)>=12}
            assert p.date.isin(daily).all();value=p.date.map(daily)
            for rule,c in [('C05',.5),('C10',1),('C20',2)]:estimate[rule]=base.to_numpy()*np.exp(np.clip(c*value,-np.log(2),np.log(2)))
    for rule in RULES[n]:p['add_'+rule]=term;p[f'H{n}_{rule}']=estimate[rule]+term
    return p


def audit_registry(n):
    root=ROOT/f'krug_{n}'
    rez=pd.read_csv(root/'REZ.csv').rename(columns={'h':'gorizont'})
    pop=pd.read_csv(root/f'POPYTKI_k{n}.csv')
    keys=['gorizont','period','pravilo']
    joined=pop.merge(rez,on=keys,validate='one_to_one',suffixes=('_pop','_rez'))
    assert len(joined)==len(pop)==len(rez.loc[rez.pravilo.isin(pop.pravilo)])
    np.testing.assert_array_equal(joined.m17_pop,joined.m17_rez)
    opened=pd.read_csv(root/f'OTKRYTIYA_k{n}.csv')
    expected=pop.loc[pop.period.isin(['full','T2019']),keys].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(opened[keys].sort_values(keys).reset_index(drop=True),expected)
    print(n,len(pop),'registered metrics;',len(opened),'opening rows: PASS')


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
    audit_registry(n)
    print(n,checked,'forecast/input/addition comparisons; maximum',maximum,'QLIKE/DM/Holm/metrics/coverage: PASS')


if __name__=='__main__':
    import sys
    for n in list(map(int,sys.argv[1:])) or [45,46,47]:audit(n)

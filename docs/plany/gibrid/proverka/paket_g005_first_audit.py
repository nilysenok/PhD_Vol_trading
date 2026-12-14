"""Independent reconstruction of the three-rule G005_FIRST descriptive package."""
from pathlib import Path
import hashlib
import importlib.util
import numpy as np
import pandas as pd
from scipy import stats


def load(name):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

h37=load('paket_h37_audit');a123=load('krugi123_128');a99=load('krugi99_101');a108=load('krugi108_110')
DOC=Path('docs/plany/gibrid/paket/G005_FIRST')
DATA=Path('data/regen/gl3v_gibrid/paket/G005_FIRST')
KEY=['ticker','date','tp','rv']
RULES=['H99_N63','H99_N252','H108_N63']
METRICS=['QLIKE','RMSE x1e4','MAE x1e4','n']


def attribution(k,l,m,d):
    return .25*m,.75*m,.25*m*k,.75*m*l,d


def reconstructed(period,h,unused1=None,unused2=None,unused3=None):
    raw=a123.prev.source(period,h).assign(period_tag=period);P105,V,D0=a123.layers(period,h)
    F=(.25*raw.f_harj+.75*raw.B).to_numpy();base=V+D0;out={}
    for N in (63,252):
        q,last=a99.ratios(raw.date,a99.closes(period),N);T=np.where(np.isnan(q),1.,np.sqrt(q))
        out[f'H99_N{N}']=(base*T,T*V/F,T*D0)
    intraday=a108.multipliers(raw.date,a108.observed(period),108,63)
    T=intraday*(P105/base)
    out['H108_N63']=(P105*intraday,T*V/F,T*D0)
    return raw,out


def close(a,b):
    np.testing.assert_allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),rtol=1e-10,atol=1e-13)


def all_dm(p,difference,h):
    d=(difference/(17*p.groupby('ticker').ticker.transform('size'))).groupby(p.date).sum().to_numpy()
    T=len(d);lag=max(h-1,int(4*(T/100)**(2/9)));c=d-d.mean()
    lrv=(np.dot(c,c)+sum(2*(1-k/(lag+1))*np.dot(c[k:],c[:-k]) for k in range(1,lag+1)))/T
    dm=d.mean()/np.sqrt(lrv/T);zh=dm*np.sqrt((T+1-2*h+h*(h-1)/T)/T)
    return dict(delta_m17=d.sum(),T=T,lag=lag,mean_d=d.mean(),lrv=lrv,dm=dm,
                p2=2*stats.norm.sf(abs(dm)),p1=stats.norm.sf(dm),dm_hln=zh,
                p2_hln=2*stats.t.sf(abs(zh),T-1),p1_hln=stats.t.sf(zh,T-1))


def manifest():
    rows=pd.read_csv(DOC/'MANIFEST.csv');assert len(rows)==28 and rows.file.is_unique
    expected={p.name for p in DATA.glob('*.parquet')}|{p.name for p in DOC.glob('*.csv') if p.name!='MANIFEST.csv'}
    assert set(rows.file)==expected
    for r in rows.itertuples():
        path=(DATA if r.file.endswith('.parquet') else DOC)/r.file
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r.sha256
        assert len(pd.read_parquet(path) if path.suffix=='.parquet' else pd.read_csv(path))==r.n


def audit():
    manifest()
    events63=events72=prices=None
    summary=pd.read_csv(DOC/'SUMMARY.csv').set_index(['period','h','model'])
    annual=pd.read_csv(DOC/'PO_GODAM.csv').set_index(['period','h','model','year'])
    papers=pd.read_csv(DOC/'PO_BUMAGAM.csv').set_index(['period','h','model','ticker'])
    weights=pd.read_csv(DOC/'VESA_VO_VREMENI.csv',parse_dates=['date']).set_index(['period','h','date','rule'])
    contrib=pd.read_csv(DOC/'VKLAD_KOMPONENT.csv',parse_dates=['date']).set_index(['period','h','date','rule'])
    pair=pd.read_csv(DOC/'POPARNO.csv').set_index(['period','h','rule','model'])
    assert len(summary)==72 and summary.index.is_unique
    assert set(summary.index.get_level_values('model'))==set(RULES)|{'HARJ_K11','HARJ_K14','LightGBM_component','LightGBM_closed','XGBoost_shared'}
    assert len(pair)==180 and pair.index.is_unique
    assert set(pair.index.get_level_values('rule'))==set(RULES)
    for table in (annual,papers,weights,contrib):assert table.index.is_unique
    pvalues={};checked=0;expected_years=set();expected_papers=set();expected_dates=set();bests={}
    for period in ('full','T2019','extended'):
        for h in (1,5,22):
            raw,own=reconstructed(period,h,events63,events72,prices)
            q=h37.frame(period,h)
            pd.testing.assert_frame_equal(raw[KEY],q[KEY],check_dtype=False)
            strategy=pd.read_parquet(DATA/f'STRATEGY_{period}_h{h}.parquet')
            facts=pd.read_parquet(DATA/f'FACTS_{period}_h{h}.parquet')
            assert set(strategy)=={'ticker','date','HARJ_K14','LightGBM_component'}|{name for name in RULES}|{f'{tag}_{name}' for tag in ('wK','wL','k','l','D') for name in RULES}
            assert set(facts)==set(KEY)|{f'loss_{name}' for name in RULES}
            pd.testing.assert_frame_equal(strategy[['ticker','date']],q[['ticker','date']],check_dtype=False)
            pd.testing.assert_frame_equal(facts[KEY],q[KEY],check_dtype=False)
            assert not set(['tp','rv']+[f'loss_{name}' for name in RULES])&set(strategy.columns)
            close(strategy.HARJ_K14,q.HARJ_K14);close(strategy.LightGBM_component,q.LightGBM_component)
            pred,losses=h37.benchmarks(q,period,h)
            pred.pop('H37_G');losses.pop('H37_G')
            if period in ('full','T2019'):bests[period,h]=min(h37.metrics(q,pred[k],losses[k])[0] for k in ('HARJ_K14','LightGBM_closed','XGBoost_shared'))
            for name,(f,m,d) in own.items():
                wK,wL,k,l,d=attribution(q.HARJ_K14.to_numpy(),q.LightGBM_component.to_numpy(),m,d)
                for col,v in [(name,f),(f'wK_{name}',wK),(f'wL_{name}',wL),(f'k_{name}',k),(f'l_{name}',l),(f'D_{name}',d)]:
                    close(strategy[col],v);checked+=len(q)
                close(k+l+d,f);close(wK+wL,m)
                expected_dates.update((period,h,date,name) for date in q.date.unique())
                pred[name]=f;ratio=q.rv.to_numpy()/f;losses[name]=ratio-1-np.log(ratio)
                close(facts[f'loss_{name}'],losses[name]);checked+=len(q)
                expected=pd.DataFrame({'date':q.date,'wK':wK,'wL':wL,'k':k,'l':l,'D':d}).groupby('date').mean()
                for col in ('wK','wL'):close(expected[col],weights.xs((period,h,name),level=('period','h','rule')).sort_index()[col])
                for col in ('k','l','D'):close(expected[col],contrib.xs((period,h,name),level=('period','h','rule')).sort_index()[col])
            for name,f in pred.items():
                expected_years.update((period,h,name,int(year)) for year in q.date.dt.year.unique())
                expected_papers.update((period,h,name,ticker) for ticker in q.ticker.unique())
                close(h37.metrics(q,f,losses[name]),summary.loc[(period,h,name),METRICS])
                for year,g in q.groupby(q.date.dt.year):close(h37.metrics(g,np.asarray(f)[g.index],np.asarray(losses[name])[g.index]),annual.loc[(period,h,name,year),METRICS])
                for ticker,g in q.groupby('ticker'):close(h37.metrics(g,np.asarray(f)[g.index],np.asarray(losses[name])[g.index]),papers.loc[(period,h,name,ticker),METRICS])
            for rule in RULES:
                for model in ('HARJ_K11','HARJ_K14','LightGBM_component','LightGBM_closed','XGBoost_shared'):
                    for label,mask in [(period,np.ones(len(q),bool))]+([('full_bez2022',q.date.dt.year.ne(2022).to_numpy())] if period=='full' else []):
                        own_dm=all_dm(q.loc[mask],pd.Series(losses[model]-losses[rule],index=q.index).loc[mask],h)
                        key=(label,h,rule,model);close(list(own_dm.values()),pair.loc[key,list(own_dm)]);pvalues[key]=own_dm['p2']
            print('PASS forecasts/aggregates',period,h,flush=True)
    assert set(annual.index)==expected_years and set(papers.index)==expected_papers
    assert set(weights.index)==expected_dates and set(contrib.index)==expected_dates
    membership(bests)
    ps=pd.DataFrame([dict(period=k[0],h=k[1],rule=k[2],model=k[3],p2=v) for k,v in pvalues.items()])
    for _,g in ps.groupby(['period','rule','model']):
        target=[pair.loc[(r.period,r.h,r.rule,r.model),'p2_holm3'] for r in g.itertuples()]
        close(h37.prev.a.old.holm(g.p2.to_numpy()),target)
    for _,g in ps.loc[ps.model.isin(['HARJ_K14','LightGBM_closed','XGBoost_shared'])].groupby(['period','rule']):
        assert len(g)==9
        close(h37.prev.a.old.holm(g.p2.to_numpy()),[pair.loc[(r.period,r.h,r.rule,r.model),'p2_holm_closed_family'] for r in g.itertuples()])
        close([pair.loc[(r.period,r.h,r.rule,r.model),'closed_family_size'] for r in g.itertuples()],np.full(9,9))
    for filename,periods in [('TABL_3_5.csv',['T2019']),('TABL_3_6.csv',['full','extended'])]:
        table=pd.read_csv(DOC/filename);assert len(table)*3==sum(summary.index.get_level_values('period').isin(periods))
        for row in table.to_dict('records'):
            for h in (1,5,22):
                for metric in METRICS:close(row[f'{metric} h={h}'],summary.loc[(row['period'],h,row['model']),metric])
    pd.testing.assert_frame_equal(pd.read_csv(DOC/'TABL_3_7.csv'),pd.read_csv(DOC/'POPARNO.csv'))
    table=pd.read_csv(DOC/'TABL_3_8.csv');assert len(table)==len(summary)
    for row in table.to_dict('records'):
        metric=next(m for m in METRICS[:3] if row['row'].startswith(m+' '));name=row['row'][len(metric)+1:]
        for h in (1,5,22):close(row[str(h)],summary.loc[(row['period'],h,name),metric])
    print('G005_FIRST PASS:',checked,'forecast/weight/contribution/loss cells; metrics, DM, Holm, tables',flush=True)


def membership(bests):
    included=[]
    rounds=[*range(63,66),*range(69,90),*range(93,123),*range(126,132)]
    keys=[(period,h) for period in ('full','T2019') for h in (1,5,22)]
    for n in rounds:
        table=pd.read_csv(Path('docs/plany/gibrid')/f'krug_{n}/REZ.csv')
        for rule,g in table.loc[table.period.isin(['full','T2019'])].groupby('pravilo'):
            assert len(g)==6 and not g.duplicated(['period','h']).any()
            indexed=g.set_index(['period','h']).m17
            if all(indexed.loc[key]<bests[key] for key in keys):included.append(rule)
    assert set(included)==set(RULES),(included,RULES)
    print('PASS exact closed-benchmark six-first membership:',included,flush=True)


if __name__=='__main__':audit()

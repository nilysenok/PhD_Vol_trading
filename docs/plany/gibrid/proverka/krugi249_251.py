"""Independent K252–254 fixed early-prior geometry and mature peer errors."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import math
import hashlib
import json
import numpy as np
import pandas as pd


def load(name):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


old=load('krugi192_194');early=load('krugi195_197')
prev,lead,ROOT,DATA,inputs=old.prev,old.lead,old.ROOT,old.DATA,old.inputs
RULES={n:('P5','P22','P63') for n in (249,250,251)}
RMSE_ROWS=[];GEOMETRY_CHECKS=[]


def geometry(q):
    q=np.asarray(q,dtype=float)
    assert q.shape==(17,) and np.isfinite(q).all() and (q>0).all()
    logq=np.log(q);distance=abs(logq[:,None]-logq[None,:])
    scale=distance.sum(axis=1)/16
    ratio=np.divide(distance,scale[:,None],out=np.zeros_like(distance),where=scale[:,None]>0)
    weight=np.exp(-ratio);np.fill_diagonal(weight,0.)
    assert (weight.sum(axis=1)>0).all()
    return distance,weight


def response(history,query,q,m):
    universe=list(q.index);_,weight=geometry(q.to_numpy())
    assert len(universe)==17 and not history.duplicated(['ticker','tp']).any()
    error=np.clip(history.rv.to_numpy()/history.F.to_numpy(),.125,8.)
    table=history[['ticker','tp']].assign(error=error).pivot(index='tp',columns='ticker',values='error')
    table=table.reindex(columns=universe).dropna(how='any').sort_index()
    means=table.rolling(63,min_periods=1).mean().to_numpy()
    Q=np.einsum('tj,ij->ti',means,weight)/weight.sum(axis=1)[None,:]
    G=np.repeat(means.mean(axis=1)[:,None],17,axis=1)
    Q[:21]=1.;G[:21]=1.
    pos=table.index.searchsorted(query.date,side='left')
    own=pd.Index(universe).get_indexer(query.ticker);assert (own>=0).all()
    Q=np.vstack([np.ones((1,17)),Q])[pos,own]
    G=np.vstack([np.ones((1,17)),G])[pos,own]
    return Q,G,np.log((m*Q+22)/(m*G+22))


@lru_cache(None)
def parameters():
    #Independent prior reconstruction uses frozen validation.train, no fit/new scores.
    return early.all_parameters()


@lru_cache(None)
def prior(period,h,n):
    selected='full' if period=='extended' else period
    q=parameters().xs((n-54,selected,h),level=('n','period','h')).q.sort_index()
    d,w=geometry(q.to_numpy())
    digest=lambda x:hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest()
    GEOMETRY_CHECKS.append(dict(period=period,validation_year=2016 if selected=='full' else 2018,
        h=h,n=n,source_prior=n-54,tickers=list(q.index),q=list(map(float,q)),
        distance_sha256=digest(d),weight_sha256=digest(w)))
    return q


def forecasts(rows,h,n,events,prices):
    reference=lead.status.forecast(rows,h,44,events,prices);p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=reference.H44_W75
    period=rows.period_tag.iloc[0];source=old.support(period,h);q=prior(period,h,n)
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],source[['ticker','date','tp','rv']],check_exact=True)
    columns=['M','L','D','state','w','C','H152_P22'];p[columns]=source[columns].to_numpy()
    p['priorQ']=p.ticker.map(q).to_numpy();out={}
    for rule in RULES[n]:
        value=p.copy();value['Qpeer'],value['Gpeer'],value['B']=response(source,source,q,int(rule[1:]))
        value[f'H{n}_{rule}']=old.apply(source,value.B.to_numpy());out[rule]=value
    return out


def rmse_comparison(n):
    doc=ROOT/f'krug_{n}'
    table=pd.read_csv(doc/'RMSE_MAE.csv').set_index(['h','period','pravilo'])
    prior=pd.read_csv(ROOT/'krug_108/RMSE_MAE.csv').set_index(['h','period','pravilo'])
    for period in ('full','T2019','extended'):
        baseline={}
        references={}
        for N in (5,22,63):
            name=f'H108_N{N}';p=pd.read_parquet(DATA/f'krug_108/{name}_{period}_h1.parquet')
            for label,g in [(period,p)]+([('full_bez2022',p.loc[p.date.dt.year.ne(2022)])] if period=='full' else []):
                value=float(np.sqrt(np.mean((g[name]-g.rv)**2)))
                np.testing.assert_allclose(value,prior.loc[(1,label,name),'rmse'],rtol=1e-12,atol=1e-14)
                baseline[label,name]=value
                if n==249:RMSE_ROWS.append(dict(period=label,model=name,rmse=value))
            references[name]=p[['ticker','date','tp','rv']]
        for rule in RULES[n]:
            name=f'H{n}_{rule}';p=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h1.parquet')
            for ref in references.values():pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],ref,check_exact=True)
            for label,g in [(period,p)]+([('full_bez2022',p.loc[p.date.dt.year.ne(2022)])] if period=='full' else []):
                value=float(np.sqrt(np.mean((g[name]-g.rv)**2)))
                np.testing.assert_allclose(value,table.loc[(1,label,name),'rmse'],rtol=1e-12,atol=1e-14)
                row=dict(period=label,model=name,rmse=value)
                row.update({f'delta_vs_H108_N{N}':value-baseline[label,f'H108_N{N}'] for N in (5,22,63)})
                RMSE_ROWS.append(row)
    print(n,'h1 RMSE compared with all3 original108 rows on identical keys PASS',flush=True)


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
                for col in (name,'baseline','baseline_reference','M','L','D','state','w','C','H152_P22','priorQ','Qpeer','Gpeer','B'):
                    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14)
                    maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
                assert cover.loc[(h,period,name),'n'] == len(p)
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


def benchmark_tables(n, rule):
    """Independent pairwise DM and multiplicity checks using already verified forecast files."""
    name = f'H{n}_{rule}'
    doc, data = ROOT/f'krug_{n}', DATA/f'krug_{n}'
    table = pd.read_csv(doc/'DM_BENCHMARKS.csv'); table = table.loc[table.pravilo.eq(name)].set_index(['h', 'period', 'benchmark'])
    coverage = pd.read_csv(doc/'COVERAGE.csv').set_index(['h', 'period', 'pravilo'])
    events, prices = inputs()
    pvalues = {}
    for period in ('full', 'T2019', 'extended'):
        for h in (1, 5, 22):
            saved = pd.read_parquet(data/f'{name}_{period}_h{h}.parquet')
            p = prev.source(period, h)
            np.testing.assert_array_equal(saved[['ticker', 'date', 'tp']].to_numpy(), p[['ticker', 'date', 'tp']].to_numpy())
            reference = lead.status.forecast(p, h, 44, events, prices).H44_W75
            row = coverage.loc[(h, period, name)]
            assert row['n'] == len(p)
            assert row['changed'] == int(saved[name].ne(reference).sum())
            if period != 'full':
                continue
            panel = pd.read_parquet(DATA/f'panel/PANEL_full_h{h}.parquet', columns=['ticker', 'date', 'f_harj', 'f_xgb'])
            # h5's closed component is scored by mean seed losses, not QLIKE(mean forecast).
            suffix = '22k1' if h == 22 else str(h)
            loss_path = DATA.parents[2].parent/f'PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_POTERI_full_h{suffix}.parquet'
            losses = pd.read_parquet(loss_path, columns=['ticker', 'date', 'loss']).rename(columns={'loss': 'lgbm_loss'})
            if h == 5:
                seeds = pd.read_parquet(loss_path.with_name('LGBM_NH_ZERNA_full_h5.parquet'))
                seeds = seeds.loc[seeds.rv.gt(0)].copy()
                assert set(seeds.seed.unique()) == {42, 43, 44}
                ratio = seeds.rv/seeds.f
                seeds['independent_seed_loss'] = ratio-1-np.log(ratio)
                grouped = seeds.groupby(['ticker', 'date']).agg(independent_seed_loss=('independent_seed_loss', 'mean'), seed_count=('seed', 'size')).reset_index()
                assert grouped.seed_count.eq(3).all()
                paired = losses.merge(grouped, on=['ticker', 'date'], validate='one_to_one')
                np.testing.assert_allclose(paired.lgbm_loss, paired.independent_seed_loss, rtol=2e-12, atol=2e-13)
            panel = panel.merge(losses, on=['ticker', 'date'], validate='one_to_one')
            aligned = saved[['ticker', 'date', 'rv', name]].merge(panel, on=['ticker', 'date'], validate='one_to_one')
            for label, frame in [('full', aligned), ('full_bez2022', aligned.loc[aligned.date.dt.year.ne(2022)])]:
                for model in ('harj', 'xgb', 'lgbm'):
                    payload = frame.copy()
                    ratio = payload.rv/payload[name]
                    hybrid_loss = ratio-1-np.log(ratio)
                    if model == 'lgbm':
                        component_loss = payload.lgbm_loss
                    else:
                        ratio = payload.rv/payload[f'f_{model}']
                        component_loss = ratio-1-np.log(ratio)
                    d = (component_loss-hybrid_loss)/(17*payload.groupby('ticker').rv.transform('size'))
                    daily = d.groupby(payload.date).sum().to_numpy()
                    number = len(daily)
                    lag = max(h-1, int(4*(number/100)**(2/9)))
                    center = daily-daily.mean()
                    covariance = [np.dot(center[k:], center[:number-k])/number for k in range(lag+1)]
                    variance = covariance[0]+2*sum((1-k/(lag+1))*covariance[k] for k in range(1, lag+1))
                    statistic = daily.mean()/math.sqrt(variance/number)
                    pvalue = math.erfc(abs(statistic)/math.sqrt(2))
                    key = h, label, model
                    np.testing.assert_allclose(pvalue, table.loc[key, 'p2'], rtol=2e-8, atol=2e-13, err_msg=str(key))
                    np.testing.assert_allclose(statistic, table.loc[key, 'dm'], rtol=2e-8, atol=2e-12)
                    assert number == table.loc[key, 'T'] and lag == table.loc[key, 'lag']
                    pvalues[key] = pvalue
    for period in ('full', 'full_bez2022'):
        keys = [(h, period, model) for h in (1, 5, 22) for model in ('harj', 'xgb', 'lgbm')]
        np.testing.assert_allclose(prev.a.old.holm([pvalues[k] for k in keys]), [table.loc[k, 'p2_holm9'] for k in keys], rtol=2e-8, atol=2e-13)
        harj = [(h, period, 'harj') for h in (1, 5, 22)]
        np.testing.assert_allclose(prev.a.old.holm([pvalues[k] for k in harj]), [table.loc[k, 'p2_holm3_harj'] for k in harj], rtol=2e-8, atol=2e-13)
    print(n, 'coverage n/changed and pairwise DM/Holm9/Holm3 against closed three PASS', flush=True)



if __name__=='__main__':
    import sys
    parameters() #all306 early constants verified before any new forecast metrics
    for n in list(map(int,sys.argv[1:])) or [249,250,251]:
        audit(n)
        rmse_comparison(n)
        for rule in RULES[n]:benchmark_tables(n, rule)

    pd.DataFrame(RMSE_ROWS).to_csv(ROOT/'proverka/RMSE_249_251_VS108.csv',index=False)

    for n in (249,250,251):
        for h in (1,5,22):
            pair=[r for r in GEOMETRY_CHECKS if r['n']==n and r['h']==h and r['period'] in ('full','extended')]
            if len(pair)==2:assert pair[0]['distance_sha256']==pair[1]['distance_sha256'] and pair[0]['weight_sha256']==pair[1]['weight_sha256']
    (ROOT/'proverka/GEOMETRY_249_251_CHECK.json').write_text(json.dumps(GEOMETRY_CHECKS,indent=2)+'\n')

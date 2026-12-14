"""Independent K216–218 weighted normal equations on verified H199 coordinates."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import math
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked192',Path(__file__).with_name('krugi192_194.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
prev,lead,ROOT,DATA,inputs=old.prev,old.lead,old.ROOT,old.DATA,old.inputs
RULES={n:('P5','P22','P63') for n in (213,214,215)}
RMSE_ROWS=[]


def regression(frame,x,n,h,k):
    assert not frame.duplicated(['ticker','tp']).any()
    count=frame.groupby('tp').ticker.transform('nunique').to_numpy()
    market_weight=np.ones(len(frame));paper_weight=np.ones(len(frame))
    if n in (213,215):market_weight/=count
    if n in (214,215):market_weight/=h;paper_weight/=h
    y=np.clip(frame.rv.to_numpy()/frame.F.to_numpy(),.125,8.)-1
    covariance=np.einsum('ni,nj->nij',x,x);rhs=x*y[:,None]
    market_H=covariance*market_weight[:,None,None];market_g=rhs*market_weight[:,None]
    columns={f'q{j}':market_H.reshape(len(x),9)[:,j] for j in range(9)}
    columns.update({f'g{j}':market_g[:,j] for j in range(3)})
    pooled=pd.DataFrame(columns).assign(tp=frame.tp.to_numpy()).groupby('tp').sum().cumsum()
    pos=np.searchsorted(pooled.index.to_numpy(),frame.date.to_numpy(),side='left')
    total_H=np.concatenate([np.zeros((1,3,3)),pooled[[f'q{j}' for j in range(9)]].to_numpy().reshape(-1,3,3)])
    total_g=np.vstack([np.zeros((1,3)),pooled[[f'g{j}' for j in range(3)]].to_numpy()])
    common=np.linalg.solve(total_H[pos]+17*np.eye(3),total_g[pos,:,None])[...,0]
    local_H=covariance*paper_weight[:,None,None];local_g=rhs*paper_weight[:,None]
    beta=np.zeros_like(x)
    for ticker,rows in frame.groupby('ticker').indices.items():
        indices=np.asarray(rows);indices=indices[np.argsort(frame.tp.to_numpy()[indices],kind='stable')]
        H=np.concatenate([np.zeros((1,3,3)),np.cumsum(local_H[indices],axis=0)])
        g=np.vstack([np.zeros((1,3)),np.cumsum(local_g[indices],axis=0)])
        count=np.searchsorted(frame.tp.to_numpy()[indices],frame.date.to_numpy()[rows],side='left')
        beta[rows]=np.linalg.solve(H[count]+k*np.eye(3),(g[count]+k*common[rows])[...,None])[...,0]
    return np.clip(np.einsum('ij,ij->i',x,beta),-np.log(2),np.log(2)),beta


@lru_cache(None)
def triples(period):
    joined=None
    for h in (1,5,22):
        p=pd.read_parquet(DATA/f'krug_152/H152_P22_{period}_h{h}.parquet',columns=['ticker','date','tp','rv','H152_P22'])
        assert not p.duplicated(['ticker','tp']).any()
        p=p.rename(columns={'date':f'd{h}','rv':f'r{h}','H152_P22':f'f{h}'})
        joined=p if joined is None else joined.merge(p,on=['ticker','tp'],how='inner',validate='one_to_one')
    assert (joined.d22.lt(joined.d5)&joined.d5.lt(joined.d1)&joined.d1.lt(joined.tp)).all()
    np.testing.assert_array_equal(joined.r1,joined.r5);np.testing.assert_array_equal(joined.r1,joined.r22)
    assert joined[['f1','f5','f22','r1']].gt(0).all().all()
    a=np.clip(np.log(joined.f5/joined.f22),-2,2)
    b=np.clip(np.log(joined.f1/joined.f5),-2,2)
    e=np.clip(np.log(joined.r1/joined.f1),-2,2)
    joined[['x1','x2','x3']]=np.column_stack([a*b,a*e,b*e])
    return joined.sort_values(['ticker','tp']).reset_index(drop=True)


def features(history,query):
    result=np.zeros((len(query),3))
    for ticker,rows in query.groupby('ticker').indices.items():
        p=history.loc[history.ticker.eq(ticker)].sort_values('tp')
        if p.empty:continue
        means=p[['x1','x2','x3']].rolling(22,min_periods=1).mean().to_numpy()
        count=p.tp.searchsorted(query.iloc[rows].date,side='left')
        result[rows]=np.vstack([np.zeros((1,3)),means])[count]
    return result


@lru_cache(None)
def support(period,h):
    p=old.support(period,h).copy()
    stored=pd.read_parquet(DATA/f'krug_199/H199_P22_{period}_h{h}.parquet',columns=['ticker','date','tp','x1','x2','x3'])
    pd.testing.assert_frame_equal(p[['ticker','date','tp']],stored[['ticker','date','tp']],check_exact=True)
    own=features(triples(period),p)
    np.testing.assert_allclose(own,stored[['x1','x2','x3']].to_numpy(),rtol=1e-12,atol=1e-14)
    p[['x1','x2','x3']]=stored[['x1','x2','x3']].to_numpy()
    return p


def forecasts(rows,h,n,events,prices):
    reference=lead.status.forecast(rows,h,44,events,prices);p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=reference.H44_W75
    period=rows.period_tag.iloc[0];source=support(period,h)
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],source[['ticker','date','tp','rv']],check_exact=True)
    columns=['M','L','D','state','w','C','H152_P22','x1','x2','x3'];p[columns]=source[columns].to_numpy()
    x=source[['x1','x2','x3']].to_numpy();out={}
    for rule in RULES[n]:
        value=p.copy();value['B'],beta=regression(source,x,n,h,int(rule[1:]))
        value[['b1','b2','b3']]=beta;value[f'H{n}_{rule}']=old.apply(source,value.B.to_numpy());out[rule]=value
    return out


def h1_equivalence(n):
    if n not in (214,215):return
    reference=199 if n==214 else 213
    for period in ('full','T2019','extended'):
        for rule in RULES[n]:
            name=f'H{n}_{rule}';other=f'H{reference}_{rule}'
            a=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h1.parquet')
            b=pd.read_parquet(DATA/f'krug_{reference}/{other}_{period}_h1.parquet')
            pd.testing.assert_frame_equal(a[['ticker','date','tp','rv']],b[['ticker','date','tp','rv']],check_exact=True)
            np.testing.assert_allclose(a[name],b[other],rtol=1e-12,atol=1e-14)
            for col in ['x1','x2','x3','b1','b2','b3','B']:np.testing.assert_allclose(a[col],b[col],rtol=1e-12,atol=1e-14)
    print(n,f'h1 identity vs{reference} all periods/same k PASS',flush=True)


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
                if n==213:RMSE_ROWS.append(dict(period=label,model=name,rmse=value))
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
                for col in (name,'baseline','baseline_reference','M','L','D','state','w','C','H152_P22','x1','x2','x3','B','b1','b2','b3'):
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
    for n in list(map(int,sys.argv[1:])) or [213,214,215]:
        audit(n)
        h1_equivalence(n)
        rmse_comparison(n)
        for rule in RULES[n]:benchmark_tables(n, rule)

    pd.DataFrame(RMSE_ROWS).to_csv(ROOT/'proverka/RMSE_213_215_VS108.csv',index=False)

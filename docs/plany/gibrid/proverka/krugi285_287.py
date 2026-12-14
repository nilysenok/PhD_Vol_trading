"""Independent K288–290 h1 corporate-news response transfer; real-data gated."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import math
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked192',Path(__file__).with_name('krugi192_194.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
prev,lead,ROOT,DATA,inputs=old.prev,old.lead,old.ROOT,old.DATA,old.inputs
RULES={n:('P5','P22','P63') for n in (285,286,287)}
RMSE_ROWS=[]


APPROVED=False


def require_gate():
    import json,hashlib
    assert APPROVED, 'Explicit parent admission and --meetings-approved required'
    gate=json.loads((Path(__file__).parent/'meetings_ACTIVE_CHECK.json').read_text())
    assert gate['status']=='PASS' and gate['date_end']=='2026-02-03'
    path=Path(__file__).parent/'meetings_ACTIVE_INDEPENDENT.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==gate['sha256']
    for item in gate['source_sha256']:
        source=ROOT.parents[2]/item['path']
        assert hashlib.sha256(source.read_bytes()).hexdigest()==item['sha256']
    return path


@lru_cache(None)
def active():
    p=pd.read_csv(require_gate(),dtype=str)
    for col in ('date','plan','known'):p[col]=pd.to_datetime(p[col])
    assert p.known.le(p.date).all() and p.date.le(p.plan).all()
    assert not p.duplicated(['date','ticker','plan']).any()
    return p


def plan_features(rows,PF,plans,n):
    out=np.zeros((len(rows),3))
    if n==274:plans=plans.loc[plans.code.eq('MEET')]
    elif n==275:plans=plans.loc[plans.code.eq('XMET')]
    else:assert n==273
    index={(r.ticker,r.date):i for i,r in enumerate(rows.itertuples())}
    for r in plans.itertuples():
        i=index.get((r.ticker,r.date))
        if i is None:continue
        assert r.known<=r.date<=r.plan
        center=r.plan
        while center.weekday()>4:center+=pd.Timedelta(days=1)
        before=center-pd.Timedelta(days=1)
        while before.weekday()>4:before-=pd.Timedelta(days=1)
        after=center+pd.Timedelta(days=1)
        while after.weekday()>4:after+=pd.Timedelta(days=1)
        out[i]=np.maximum(out[i],[pd.Timestamp(PF[i])==v for v in (before,center,after)])
    return out


@lru_cache(None)
def meeting_projection(period,h):
    spec=importlib.util.spec_from_file_location('checked270',Path(__file__).with_name('krugi270_272.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.projection(period,h)


def news_events(records,n):
    p=records.loc[records.code.isin(['MEET','XMET']) & records.ticker.ne('') & records.ref.ne('') & records['isin'].ne('')].copy()
    p['numeric_id']=pd.to_numeric(p.id)
    p=p.sort_values(['time','numeric_id'],kind='stable').drop_duplicates(['isin','ref','known'],keep='last')
    valid=p.status.eq('plan') & p.plan.notna() & p.plan.ge(p.known)
    first=p.loc[valid].sort_values(['known','time','numeric_id'],kind='stable').groupby(['isin','ref'],sort=False).head(1).index
    if n==279:return p.loc[p.index.isin(first)].copy()
    if n==280:return p.loc[valid & ~p.index.isin(first)].copy()
    assert n==281
    return p.loc[p.status.eq('cancel')].copy()


def news_features(rows,records,n):
    events=news_events(records,n);out=np.zeros((len(rows),3))
    for ticker,ix in rows.groupby('ticker',sort=False).indices.items():
        dates=np.sort(events.loc[events.ticker.eq(ticker),'known'].to_numpy(dtype='datetime64[ns]'))
        query=rows.iloc[ix].date.to_numpy()
        for j,(lo,hi) in enumerate(((0,2),(3,7),(8,21))):
            left=query-np.timedelta64(hi,'D');right=query-np.timedelta64(lo,'D')
            counts=np.searchsorted(dates,right,side='right')-np.searchsorted(dates,left,side='left')
            out[ix,j]=np.log1p(counts)
    return out


@lru_cache(None)
def records():
    require_gate()
    import csv,json
    rows=[]
    gate=json.loads((Path(__file__).parent/'meetings_ACTIVE_CHECK.json').read_text())
    # Only independently admitted nonempty annual inputs; no stale CSV fallback.
    for item in gate['source_sha256']:
        path=ROOT.parents[2]/item['path']
        if path.name.startswith('meetings_INDEPENDENT_') and path.suffix=='.csv':
            rows.extend(csv.DictReader(path.open()))
    p=pd.DataFrame(rows)
    for col in ('plan','known'):p[col]=pd.to_datetime(p[col],errors='coerce')
    assert p.known.notna().all() and p.known.lt('2026-01-02').all()
    return p


@lru_cache(None)
def feature_source(period,h,n):
    n0=n-6;source=old.support(period,h)
    p=pd.read_parquet(DATA/f'krug_{n0}/H{n0}_P22_{period}_h{h}.parquet',columns=['ticker','date','tp','rv','x1','x2','x3'])
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],source[['ticker','date','tp','rv']],check_exact=True)
    x=p[['x1','x2','x3']].to_numpy()
    np.testing.assert_array_equal(x,news_features(source,records(),n0))
    return source,x


def transfer(history,X,query,Q,h,k):
    y=np.clip(history.rv.to_numpy()/history.F.to_numpy(),.125,8.)-1
    covariance=np.einsum('ni,nj->nij',X,X);rhs=X*y[:,None]
    columns={f'q{j}':covariance.reshape(len(X),9)[:,j] for j in range(9)}
    columns.update({f'g{j}':rhs[:,j] for j in range(3)})
    pooled=pd.DataFrame(columns).assign(tp=history.tp.to_numpy()).groupby('tp').sum().cumsum()
    pos=pooled.index.searchsorted(query.date,side='left')
    H=np.concatenate([np.zeros((1,3,3)),pooled[[f'q{j}' for j in range(9)]].to_numpy().reshape(-1,3,3)])
    g=np.vstack([np.zeros((1,3)),pooled[[f'g{j}' for j in range(3)]].to_numpy()])
    common=np.linalg.solve(H[pos]+17*np.eye(3),g[pos,:,None])[...,0]
    beta=np.zeros((len(query),3))
    for ticker,ix in query.groupby('ticker',sort=False).indices.items():
        rows=np.flatnonzero(history.ticker.to_numpy()==ticker)
        rows=rows[np.argsort(history.tp.to_numpy()[rows],kind='stable')]
        local_H=np.concatenate([np.zeros((1,3,3)),np.cumsum(covariance[rows],axis=0)])
        local_g=np.vstack([np.zeros((1,3)),np.cumsum(rhs[rows],axis=0)])
        at=np.searchsorted(history.tp.to_numpy()[rows],query.iloc[ix].date.to_numpy(),side='left')
        beta[ix]=np.linalg.solve(local_H[at]+k*np.eye(3),(local_g[at]+k*common[ix])[...,None])[...,0]
    B=np.clip(np.einsum('ij,ij->i',Q,beta)/np.sqrt(h),-np.log(2),np.log(2))
    return B,beta


def forecasts(rows,h,n,events,prices):
    reference=lead.status.forecast(rows,h,44,events,prices);p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=reference.H44_W75
    period=rows.period_tag.iloc[0];source,x=feature_source(period,h,n);history,X=feature_source(period,1,n)
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],source[['ticker','date','tp','rv']],check_exact=True)
    columns=['M','L','D','state','w','C','H152_P22'];p[columns]=source[columns].to_numpy()
    p[['x1','x2','x3']]=x;out={}
    for rule in RULES[n]:
        value=p.copy();value['B'],beta=transfer(history,X,source,x,h,int(rule[1:]))
        value[['b1','b2','b3']]=beta;value[f'H{n}_{rule}']=old.apply(source,value.B.to_numpy())
        empty=np.all(x==0,axis=1);value.loc[empty,f'H{n}_{rule}']=source.F.to_numpy()[empty]
        if h==1:
            name0=f'H{n-6}_{rule}'
            previous=pd.read_parquet(DATA/f'krug_{n-6}/{name0}_{period}_h1.parquet',columns=['B','b1','b2','b3',name0])
            np.testing.assert_allclose(value[['B','b1','b2','b3']],previous[['B','b1','b2','b3']],rtol=1e-12,atol=1e-14)
            np.testing.assert_allclose(value[f'H{n}_{rule}'],previous[name0],rtol=1e-12,atol=1e-14)
        out[rule]=value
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
                if n==285:RMSE_ROWS.append(dict(period=label,model=name,rmse=value))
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
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('n',nargs='*',type=int,choices=RULES)
    cli.add_argument('--meetings-approved',action='store_true')
    args=cli.parse_args();APPROVED=args.meetings_approved;require_gate()
    for n in args.n or RULES:
        for period in ('full','T2019','extended'):
            for h in (1,5,22):
                for rule in RULES[n]:assert (DATA/f'krug_{n}/H{n}_{rule}_{period}_h{h}.parquet').exists()
        audit(n);rmse_comparison(n)
        for rule in RULES[n]:benchmark_tables(n,rule)
    pd.DataFrame(RMSE_ROWS).to_csv(ROOT/'proverka/RMSE_285_287_VS108.csv',index=False)

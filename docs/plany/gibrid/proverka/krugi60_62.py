"""Independent rolling/asof forecasts with explicit immutable queries."""
from pathlib import Path
import importlib.util
import hashlib
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('p57',Path(__file__).with_name('krug57.py'))
p57=importlib.util.module_from_spec(spec);spec.loader.exec_module(p57)
ROOT=p57.ROOT;DATA=p57.DATA;KEY=['ticker','date']


def load(period,h):
    p,matrix,_=p57.published(period,h)
    registered=pd.read_csv(ROOT/'PLANKI_G004.csv')
    source_names=registered.rule.tolist()
    names=[]
    for number in list(range(36,54))+[55,56]:names.extend(pd.read_csv(ROOT/f'krug_{number}/REZ.csv').pravilo.unique())
    assert len(names)==58 and set(names)==set(source_names)
    matrix=matrix[:,[source_names.index(name) for name in names]]
    q=p[KEY].copy();history=p[KEY+['tp','rv']].copy()
    for j,name in enumerate(names):q[name]=matrix[:,j];history[name]=matrix[:,j]
    return p,q,history,names


def softmax(values):
    shifted=values-np.max(values,axis=1)[:,None]
    result=np.exp(shifted);return result/result.sum(axis=1)[:,None]


def rank_average(weights,values):
    rows,k=values.shape;flat=values.ravel()
    first=np.r_[True,(flat[1:]!=flat[:-1])|(np.arange(1,len(flat))%k==0)]
    offsets=np.flatnonzero(first);sizes=np.diff(np.r_[offsets,len(flat)])
    means=np.add.reduceat(weights.ravel(),offsets)/sizes
    return np.repeat(means,sizes).reshape(rows,k)


def predict(query,history,names,window,n,return_weights=False):
    if {'rv','tp'}&set(query):raise ValueError('query contains labels')
    q=query.reset_index(drop=True);k=len(names)
    current=q[names].to_numpy();assert k>0 and (np.isfinite(current)&(current>0)).all()
    assert not q.duplicated(KEY).any()
    estimate=np.zeros(len(q));counts=np.zeros(len(q),dtype=int);weights=np.zeros_like(current)
    for ticker,g in q.groupby('ticker',sort=False):
        indices=g.index.to_numpy();present=current[indices]
        hist=history.loc[history.ticker.eq(ticker)&history.tp.lt(g.date.max())&history.rv.notna()].sort_values(['tp','date'],kind='stable').reset_index(drop=True)
        if len(hist):
            old=hist[names].to_numpy();rv=hist.rv.to_numpy()
            assert (np.isfinite(old)&(old>0)).all() and (np.isfinite(rv)&(rv>0)).all()
            if n==62:old=np.sort(old,axis=1)
            z=np.log(rv[:,None]/old);cost=np.expm1(z)-z
            if n==61:
                win=cost==cost.min(axis=1)[:,None];cost=win/win.sum(axis=1)[:,None]
            table=pd.DataFrame(cost).rolling(window,min_periods=1).sum()
            table['available']=hist.tp;table['used']=np.minimum(np.arange(1,len(hist)+1),window)
            left=g[['date']].assign(row_id=np.arange(len(g))).sort_values('date')
            aligned=pd.merge_asof(left,table.sort_values('available',kind='stable'),left_on='date',right_on='available',direction='backward',allow_exact_matches=False).sort_values('row_id')
            total=aligned[list(range(k))].fillna(0).to_numpy();used=aligned.used.fillna(0).to_numpy(dtype=int)
        else:total=np.zeros((len(g),k));used=np.zeros(len(g),dtype=int)
        w=(1+total)/(k+used[:,None]) if n==61 else softmax(-total)
        if n==62:
            order=np.argsort(present,axis=1,kind='stable');ordered=np.take_along_axis(present,order,axis=1)
            ranked=rank_average(w,ordered);w=np.zeros_like(ranked);np.put_along_axis(w,order,ranked,axis=1)
        w=w/w.sum(axis=1)[:,None]
        weights[indices]=w;counts[indices]=used;estimate[indices]=np.sum(w*present,axis=1)
    logw=np.zeros_like(weights);positive=weights>0;logw[positive]=np.log(weights[positive])
    diagnostics={'history_count':counts,'max_weight':weights.max(axis=1),'entropy':-np.sum(weights*logw,axis=1),'leading_member':weights.argmax(axis=1)}
    return (estimate,diagnostics,weights) if return_weights else (estimate,diagnostics)


def audit(n):
    root=ROOT/f'krug_{n}';data=DATA/f'krug_{n}'
    scores=pd.read_csv(root/'REZ.csv').set_index(['h','period','pravilo'])
    tests=pd.read_csv(root/'ZNACH.csv').set_index(['h','period','pravilo'])
    errors=pd.read_csv(root/'RMSE_MAE.csv').set_index(['h','period','pravilo'])
    annual=pd.read_csv(root/'PO_GODAM.csv').set_index(['h','period','pravilo','year'])
    papers=pd.read_csv(root/'PO_BUMAGAM.csv').set_index(['h','period','pravilo','ticker'])
    sources=pd.read_csv(root/'POOL_MANIFEST.csv').set_index(['period','h','member'])
    coverage=pd.read_csv(root/'COVERAGE.csv').set_index(['period','h'])
    missing=pd.read_csv(root/'EXCLUDED_EXPORT_KEYS.csv',parse_dates=['date'])
    own_missing=[];pvalues={};checked=0;maximum=0.
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            p,query,history,names=load(period,h)
            # Keep all query rows fixed while altering only still-immature history.
            cutoff=pd.Timestamp('2019-05-10' if period!='extended' else '2026-01-12')
            prefix_query=query.loc[query.date.le(cutoff)].copy()
            pruned=history.loc[history.tp.lt(cutoff)].copy()
            for name in names:
                digest=hashlib.sha256(pd.util.hash_pandas_object(query[KEY+[name]],index=False).to_numpy().tobytes()).hexdigest()
                assert sources.loc[(period,h,name),'sha256_forecast_keys']==digest
            raw=[]
            for tag in (['full','Y2026'] if period=='extended' else [period]):
                path=p57.c54.prev.a.a.SOURCE.parent/('ryady_2026' if tag=='Y2026' else 'ryady')/f'HARJ_{p57.c54.prev.a.a.NAMES[1]}_{"" if tag=="full" else tag+"_"}h{h}.parquet'
                frame=pd.read_parquet(path,columns=KEY)
                if tag=='T2019':frame=frame.loc[frame.date.dt.year.eq(2019)]
                raw.append(frame)
            raw=pd.concat(raw,ignore_index=True)
            absent=raw.merge(query[KEY],on=KEY,how='left',indicator=True).loc[lambda f:f._merge.eq('left_only'),KEY]
            own_missing.append(absent.assign(period=period,h=h))
            c=coverage.loc[(period,h)]
            assert (c.query_rows,c.raw_K14_rows,c.excluded_export_keys,c.members,c.missing_current_members)==(len(query),len(raw),len(absent),58,0)
            for window in (5,22,63):
                name=f'H{n}_N{window}'
                own,diag,w=predict(query,history,names,window,n,True)
                saved=pd.read_parquet(data/f'{name}_{period}_h{h}.parquet')
                np.testing.assert_allclose(own,saved[name],rtol=1e-9,atol=1e-13)
                maximum=max(maximum,float(np.max(abs(own-saved[name]))));checked+=len(own)
                np.testing.assert_array_equal(diag['history_count'],saved.history_count)
                np.testing.assert_allclose(diag['max_weight'],saved.max_weight,rtol=1e-8,atol=1e-10)
                np.testing.assert_allclose(diag['entropy'],saved.entropy,rtol=1e-8,atol=1e-9)
                leader=saved.leading_member.to_numpy(dtype=int)
                assert ((leader>=0)&(leader<len(names))).all()
                assert np.all(w[np.arange(len(w)),leader]>=w.max(axis=1)-1e-8)
                np.testing.assert_allclose(w.sum(axis=1),1,atol=1e-14)
                assert np.all(own>=query[names].min(axis=1).to_numpy()*(1-1e-12))
                assert np.all(own<=query[names].max(axis=1).to_numpy()*(1+1e-12))
                before,_=predict(prefix_query,history,names,window,n)
                after,_=predict(prefix_query,pruned,names,window,n)
                np.testing.assert_array_equal(before,after)
                f=p[['ticker','date','tp','rv','f_harj']].assign(H44_W75=query.H44_W75)
                f[name]=own
                np.testing.assert_array_equal(f.H44_W75,saved.H44_W75)
                for label,g in [(period,f)]+([('full_bez2022',f.loc[f.date.dt.year.ne(2022)])] if period=='full' else []):
                    key=(h,label,name);old=p57.c54.prev.a.old
                    np.testing.assert_allclose(old.qlike(g,name),scores.loc[key,'m17'],rtol=1e-9,atol=1e-11)
                    np.testing.assert_allclose(old.qlike(g,name)-old.qlike(g,'H44_W75'),scores.loc[key,'delta_vs_H44_W75'],rtol=1e-8,atol=1e-11)
                    pvalues[key]=old.pvalue(g,name,h)
                    np.testing.assert_allclose(pvalues[key],tests.loc[key,'p2'],rtol=1e-8,atol=1e-11)
                    np.testing.assert_allclose([np.sqrt(np.mean((g[name]-g.rv)**2)),np.mean(abs(g[name]-g.rv))],errors.loc[key,['rmse','mae']],rtol=1e-9,atol=1e-12)
                for ticker,g in f.groupby('ticker'):np.testing.assert_allclose(old.qlike(g,name),papers.loc[(h,period,name,ticker),'qlike'],rtol=1e-9,atol=1e-11)
                for year,g in f.groupby(f.date.dt.year):np.testing.assert_allclose(old.qlike(g,name),annual.loc[(h,period,name,year),'m17'],rtol=1e-9,atol=1e-11)
    for window in (5,22,63):
        name=f'H{n}_N{window}'
        for periods,col in [(['full'],'p2_holm3'),(['extended'],'p2_holm3'),(['full','T2019','full_bez2022'],'p2_holm9')]:
            keys=[(h,p,name) for p in periods for h in (1,5,22)]
            np.testing.assert_allclose(old.holm([pvalues[k] for k in keys]),[tests.loc[k,col] for k in keys],rtol=1e-8,atol=1e-11)
    cols=['ticker','date','period','h']
    pd.testing.assert_frame_equal(pd.concat(own_missing,ignore_index=True)[cols].sort_values(cols).reset_index(drop=True),missing[cols].sort_values(cols).reset_index(drop=True))
    assert len(sources)==522
    pop=pd.read_csv(root/f'POPYTKI_k{n}.csv');opened=pd.read_csv(root/f'OTKRYTIYA_k{n}.csv')
    assert len(pop)==36 and len(opened)==18
    joined=pop.merge(scores.reset_index().rename(columns={'h':'gorizont'}),on=['period','gorizont','pravilo'],validate='one_to_one')
    np.testing.assert_array_equal(joined.m17_x,joined.m17_y)
    print(n,checked,'forecasts and maturity/hull/weights/metrics/522sources/coverage:PASS; max forecast difference',maximum)


def audit_gates():
    published=pd.read_csv(ROOT/'PLANKI_60_62.csv')
    closed=pd.read_csv(ROOT/'paket/G28/POPARNO.csv')
    closed=closed.loc[closed.protiv.isin(['HAR-J','XGBoost','LightGBM'])]
    keys=[(period,h) for period in ('full','T2019') for h in (1,5,22)]
    best=[closed.loc[closed.period.eq(period)&closed.h.eq(h),'m17_protiv'].min() for period,h in keys]
    goal=np.array([.292,.469,.678,.207,.293,.310]);results=[]
    for number in (60,61,62):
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
    expected=pd.DataFrame(results);pd.testing.assert_frame_equal(published,expected,check_dtype=False)
    assert len(expected)==9
    print('Independent nine new gate rows:',expected[['level0','level1','level2','level3']].sum().to_dict(),':PASS')


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--gates']:audit_gates()
    else:
        for n in list(map(int,sys.argv[1:])) or [60,61,62]:audit(n)

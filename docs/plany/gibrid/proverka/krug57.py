"""Independent diagnostic hulls of the58 published predictors."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('c54',Path(__file__).with_name('krug54.py'))
c54=importlib.util.module_from_spec(spec);spec.loader.exec_module(c54)
ROOT=c54.ROOT;DATA=c54.DATA;KEY=['ticker','date','tp','rv']


def published(period,h):
    p=c54.prev.source(period,h)
    registered=pd.read_csv(ROOT/'PLANKI_G004.csv')[['round','rule']]
    assert len(registered)==58 and not registered.duplicated().any()
    columns=[];floors=[]
    for number,name in registered.itertuples(index=False,name=None):
        path=DATA/f'krug_{number}'/f'{name}_{period}_h{h}.parquet'
        frame=pd.read_parquet(path)
        assert len(frame)==len(p)
        q=p[KEY].merge(frame,on=['ticker','date'],suffixes=('_own','_saved'),validate='one_to_one',how='left')
        np.testing.assert_array_equal(q.tp_own,q.tp_saved);np.testing.assert_array_equal(q.rv_own,q.rv_saved)
        v=q[name].to_numpy();assert np.isfinite(v).all() and (v>0).all();columns.append(v)
        if number in (55,56):
            value=q['risk_floor_'+name.split('_')[-1]].to_numpy()
            assert (np.isfinite(value)|np.isnan(value)).all()
            floors.append(np.nan_to_num(value,nan=0))
    assert len(floors)==6
    return p,np.column_stack(columns),np.column_stack(floors)


def bounds(period,h):
    p,pool,floors=published(period,h)
    p54,c3=c54.bounds(period,h)
    pd.testing.assert_frame_equal(p[KEY],p54[KEY])
    pmin,pmax=pool.min(axis=1),pool.max(axis=1)
    low=np.minimum(pmin,c3['C3'][0]);high=np.maximum(pmax,c3['C3'][1])
    # Recover exact D directly from all declared saved addition arrays.
    extra=np.zeros(len(p))
    for n in range(39,45):
        paths=sorted((DATA/f'krug_{n}').glob(f'H{n}_*_{period}_h{h}.parquet'));assert len(paths)==3
        for path in paths:
            frame=pd.read_parquet(path);col=next(c for c in frame if c.startswith('add_'))
            values=p[['ticker','date']].merge(frame[['ticker','date',col]],on=['ticker','date'],validate='one_to_one',how='left')[col]
            assert values.notna().all();extra=np.maximum(extra,values)
    return p,{'P58':(pmin,pmax),'PLUS':(low,high),'FLOOR':(low,np.maximum(high,floors.max(axis=1)+extra))}


def audit():
    root=ROOT/'krug_57';rez=pd.read_csv(root/'REZ.csv').set_index(['period','h','pravilo'])
    papers=pd.read_csv(root/'PO_BUMAGAM.csv').set_index(['period','h','pravilo','ticker'])
    for period in ('full','T2019'):
        for h in (1,5,22):
            p,intervals=bounds(period,h);previous=None
            for kind,(low,high) in intervals.items():
                values=c54.minimum_loss(p.rv,low,high)
                if previous is not None:assert np.all(values<=previous+1e-10)
                previous=values
                by=pd.Series(values,index=p.index).groupby(p.ticker).mean();score=by.mean()
                row=rez.loc[(period,h,'LB57_'+kind)]
                np.testing.assert_allclose(score,row.m17,rtol=1e-12,atol=1e-13)
                assert row.target==c54.GOALS[period][h] and row.diagnostic_only and row.n==len(p)
                np.testing.assert_allclose(score-row.target,row.gap,rtol=1e-12,atol=1e-13)
                assert row.blocked==bool(score-row.target>1e-10)
                for ticker,value in by.items():np.testing.assert_allclose(value,papers.loc[(period,h,'LB57_'+kind,ticker),'lower_bound'],rtol=1e-12,atol=1e-13)
    pop=pd.read_csv(root/'POPYTKI_k57.csv');opened=pd.read_csv(root/'OTKRYTIYA_k57.csv')
    assert len(pop)==len(opened)==18
    joined=pop.merge(rez.reset_index().rename(columns={'h':'gorizont'}),on=['period','gorizont','pravilo'],validate='one_to_one')
    np.testing.assert_array_equal(joined.m17_x,joined.m17_y)
    assert opened.vid.eq('диагностическая нижняя граница').all()
    assert not (DATA/'krug_57').exists() and not (root/'ZNACH.csv').exists()
    print('57:58published models,6risk floors,18diagnostic bounds,306paper summaries:PASS')


if __name__=='__main__':audit()

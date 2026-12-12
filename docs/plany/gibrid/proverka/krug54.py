"""Independent diagnostic convex-class lower bounds; never forecasts."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('prev',Path(__file__).with_name('krugi39_41.py'))
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
ROOT=Path('docs/plany/gibrid');DATA=Path('data/regen/gl3v_gibrid')
GOALS={'full':{1:.292,5:.469,22:.678},'T2019':{1:.207,5:.293,22:.310}}


def minimum_loss(rv,low,high):
    rv,low,high=np.asarray(rv),np.asarray(low),np.asarray(high)
    assert np.all(rv>0) and np.all(low>0) and np.all(high>=low)
    difference=np.log(rv)-np.clip(np.log(rv),np.log(low),np.log(high))
    return np.expm1(difference)-difference


def raw(period,h):
    filters=[('date','>=',pd.Timestamp('2019-01-01')),('date','<',pd.Timestamp('2020-01-01'))] if period=='T2019' else None
    rows=[]
    for name in prev.a.a.NAMES:
        path=prev.a.a.SOURCE/f'HARJ_{name}_{"" if period=="full" else period+"_"}h{h}.parquet'
        rows.append(pd.read_parquet(path,columns=['ticker','date','f'],filters=filters))
    path=prev.a.LG/'data/regen/gl3v_lgbm/nh/ryady'/f'LGBM_NH_{period}_h{h}.parquet'
    rows.append(pd.read_parquet(path,columns=['ticker','date','f'],filters=filters))
    result=rows[0].rename(columns={'f':'f0'})
    for index,p in enumerate(rows[1:],1):result=result.merge(p.rename(columns={'f':f'f{index}'}),on=['ticker','date'],how='outer',validate='one_to_one')
    return result


def bounds(period,h):
    p=prev.source(period,h)
    assert p.ticker.nunique()==17
    low=np.minimum.reduce([p.f.to_numpy(),p.f_harj.to_numpy(),p.B.to_numpy()]);high=np.maximum.reduce([p.f.to_numpy(),p.f_harj.to_numpy(),p.B.to_numpy()])
    addition=np.zeros(len(p))
    for n in range(39,45):
        paths=sorted((DATA/f'krug_{n}').glob(f'H{n}_*_{period}_h{h}.parquet'))
        assert len(paths)==3
        for path in paths:
            saved=pd.read_parquet(path)
            col=next(c for c in saved if c.startswith('add_'))
            x=p[['ticker','date']].merge(saved[['ticker','date',col]],on=['ticker','date'],how='left',validate='one_to_one')
            assert x[col].notna().all();addition=np.maximum(addition,x[col].to_numpy())
    assert np.all(addition>=0)
    lower,upper=low.copy(),high.copy()
    for short in (hh for hh in (1,5,22) if hh<=h):
        x=p[['ticker','date']].merge(raw(period,short),on=['ticker','date'],how='left',validate='one_to_one')
        assert x[['f0','f1','f2']].notna().all().all()
        lower=np.minimum(lower,x[['f0','f1','f2']].min(axis=1));upper=np.maximum(upper,x[['f0','f1','f2']].max(axis=1))
    assert np.all(lower<=low) and np.all(upper>=high)
    intervals={'C1':(low,high),'C2':(low,high+addition),'C3':(np.asarray(lower),np.asarray(upper)+addition)}
    return p,intervals


def audit():
    root=ROOT/'krug_54'
    rez=pd.read_csv(root/'REZ.csv').set_index(['period','h','pravilo'])
    years=pd.read_csv(root/'PO_GODAM.csv').set_index(['period','h','pravilo','year'])
    papers=pd.read_csv(root/'PO_BUMAGAM.csv').set_index(['period','h','pravilo','ticker'])
    cover=pd.read_csv(root/'COVERAGE.csv').set_index(['period','h','klass'])
    proof=pd.read_csv(root/'PROOF.csv').set_index('pravilo')
    for period in ('full','T2019'):
        for h in (1,5,22):
            p,intervals=bounds(period,h);previous=None
            for name,(low,high) in intervals.items():
                label='LB54_'+name;loss=minimum_loss(p.rv,low,high)
                if previous is not None:assert np.all(loss<=previous+1e-10)
                previous=loss
                value=pd.Series(loss,index=p.index).groupby(p.ticker).mean().mean()
                row=rez.loc[(period,h,label)]
                np.testing.assert_allclose(value,row.m17,rtol=1e-12,atol=1e-13)
                assert row.target==GOALS[period][h]
                np.testing.assert_allclose(value-row.target,row.gap,rtol=1e-12,atol=1e-13)
                assert row.blocked==bool(value-row.target>1e-10) and row.diagnostic_only and row.n==len(p)
                cc=cover.loc[(period,h,label)]
                expected=[int(np.sum(p.rv<low)),int(np.sum((p.rv>=low)&(p.rv<=high))),int(np.sum(p.rv>high))]
                np.testing.assert_array_equal(expected,cc[['below','inside','above']])
                assert sum(expected)==len(p)
                assert cc.with_dividend==np.sum(intervals['C2'][1]>intervals['C1'][1])
                for year,g in p.groupby(p.date.dt.year):
                    own=pd.Series(loss[g.index],index=g.index).groupby(g.ticker).mean().mean()
                    np.testing.assert_allclose(own,years.loc[(period,h,label,year),'lower_bound'],rtol=1e-12,atol=1e-13)
                for ticker,g in p.groupby('ticker'):np.testing.assert_allclose(np.mean(loss[g.index]),papers.loc[(period,h,label,ticker),'lower_bound'],rtol=1e-12,atol=1e-13)
    for label,g in rez.reset_index().groupby('pravilo'):
        assert proof.loc[label,'blocked_for_all_six']==g.blocked.any()
        assert proof.loc[label,'blocked_numbers']==g.blocked.sum()
        np.testing.assert_allclose(proof.loc[label,'max_gap'],g.gap.max(),atol=1e-13,rtol=1e-12)
    import hashlib
    manifest=pd.read_csv(root/'ADDITION_MANIFEST.csv')
    assert len(manifest)==108
    for r in manifest.itertuples():
        frame=pd.read_parquet(r.path,columns=r.columns.split(','))
        digest=hashlib.sha256(pd.util.hash_pandas_object(frame,index=False).to_numpy().tobytes()).hexdigest()
        assert digest==r.sha256_normalized
    pop=pd.read_csv(root/'POPYTKI_k54.csv');opened=pd.read_csv(root/'OTKRYTIYA_k54.csv')
    assert len(pop)==len(opened)==18
    joined=pop.merge(rez.reset_index().rename(columns={'h':'gorizont'}),on=['period','gorizont','pravilo'],validate='one_to_one')
    np.testing.assert_array_equal(joined.m17_x,joined.m17_y)
    assert opened.vid.eq('диагностическая нижняя граница').all()
    assert not (DATA/'krug_54').exists()
    assert not (root/'ZNACH.csv').exists()
    print('54:18 scalar bounds, annual/paper coverage, nested intervals,108source hashes,diagnostic registry: PASS')


if __name__=='__main__':audit()

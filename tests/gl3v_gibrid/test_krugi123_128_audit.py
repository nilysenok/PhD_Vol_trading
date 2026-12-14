import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit123',Path('docs/plany/gibrid/proverka/krugi123_128.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
c=a.core


def fixture(tickers=12):
    days=pd.date_range('2019-01-01',periods=64);names=[f'T{i}' for i in range(tickers)]
    J=pd.Series(np.tile(np.arange(1,65,dtype=float),tickers),index=pd.MultiIndex.from_product([names,days],names=['ticker','date']))
    x=pd.DataFrame({'ticker':names,'date':days[-1],'B':2.})
    return x,J


def test_extra_features_include_current_J_but_not_current_RV():
    x,J=fixture();y=c.extra_features(x,J)
    for N,mean in [(1,64),(5,62),(22,53.5),(63,33)]:
        np.testing.assert_allclose(y[f'j{N}'],np.log(mean/2));np.testing.assert_allclose(y[f'm{N}'],np.log(mean/2))
    np.testing.assert_allclose(y.up,np.log(64/53.5));np.testing.assert_allclose(y.slope,np.log(62/33))
    assert 'rv' not in y


def test_market_requires_twelve_and_missing_extras_remain_missing():
    x,J=fixture(11);y=c.extra_features(x,J)
    assert y[['m1','m5','m22','m63']].isna().all().all()
    x,J=fixture();x.loc[0,'date']=pd.Timestamp('2018-12-31');y=c.extra_features(x,J)
    assert y.loc[0,['j1','j5','j22','j63']].isna().all()


def test_future_J_does_not_change_past_features():
    x,J=fixture();future=pd.Series([999.],index=pd.MultiIndex.from_tuples([('T0',pd.Timestamp('2019-12-31'))],names=['ticker','date']))
    pd.testing.assert_frame_equal(c.extra_features(x,J),c.extra_features(x,pd.concat([J,future]).sort_index()))


def test_diagnostic_overlap_and_corrected_purge(monkeypatch):
    raw=pd.MultiIndex.from_product([['T0','T1'],pd.date_range('2015-10-01','2016-02-28')],names=['ticker','date']).to_frame(index=False);raw['rv']=1.
    x=raw[['ticker','date']].assign(B=1.,d1=0.,d5=0.,d22=0.,logB=0.)
    monkeypatch.setattr(c.states,'source',lambda end:raw.copy());monkeypatch.setattr(c,'frame',lambda end,n:x.copy());c.training.cache_clear()
    p=c.training('2016-12-31',22,123);tr=p.loc[p.tp.dt.year.lt(2016)];old=p.loc[p.tp.dt.year.eq(2016)];new=old.loc[old.date.dt.year.eq(2016)]
    assert old.date.min()<tr.tp.max();assert tr.tp.max()<new.date.min()
    c.training.cache_clear()


def test_replacement_preserves_dividend_layer_and_existing_scale():
    F=np.array([1.,1.,1.,1.]);V=np.array([2.]*4);D=np.array([10.]*4);S=np.array([np.nan,.25,4.,100.])
    M=a.replacement(S,F,V,D);G=3.;P=G*(V+D)
    np.testing.assert_allclose(P*M,G*(D+V*np.array([1.,.5,2.,2.])))


def test_selected_model_early_training_bounds():
    import json
    for n in (126,127,128):
        data=json.loads((c.ROOT/f'krug_{n}/SELECTION.json').read_text())
        for period,year in [('full',2016),('T2019',2018)]:
            assert data[period]['validation_year']==year
            for model in data[period]['models'].values():assert pd.Timestamp(model['last_tp'])<=pd.Timestamp(f'{year if period=="full" else year-1}-12-31')

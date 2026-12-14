import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit66',Path('docs/plany/gibrid/proverka/krugi66_71.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def synthetic():
    p=pd.MultiIndex.from_product([[f'T{i}' for i in range(17)],pd.date_range('2014-01-01',periods=90)],names=['ticker','date']).to_frame(index=False)
    p['rv']=np.linspace(.001,.01,len(p))
    for col in a.NUM[1:]:p[col]=p.rv*.2
    return p


def test_current_and_future_close_do_not_enter():
    raw=synthetic();cut=pd.Timestamp('2014-03-01');keys=raw.loc[raw.date.between('2014-02-20',cut),['ticker','date']]
    first=a.design(raw,keys);raw.loc[raw.date.ge(cut),a.NUM]*=100
    pd.testing.assert_frame_equal(first,a.design(raw,keys),check_exact=True)
    assert first.observed.lt(first.date).all()


def test_market_asof_on_union_with_missing_session():
    raw=synthetic();keys=raw.loc[raw.date.eq('2014-03-01'),['ticker','date']]
    raw=raw.loc[~(raw.ticker.eq('T0')&raw.date.eq('2014-02-28'))]
    p=a.design(raw,keys)
    assert p.loc[p.ticker.eq('T0'),'observed'].iloc[0]==pd.Timestamp('2014-02-27')
    np.testing.assert_array_equal(p.m,p.m.iloc[0])


def test_zero_rv_is_log_floor_not_missing():
    raw=synthetic();raw.loc[raw.date.eq('2014-02-28'),'rv']=0
    x=a.design(raw,raw.loc[raw.date.eq('2014-03-01'),['ticker','date']])
    np.testing.assert_allclose(x.d1,np.log(1e-12))
    assert x.B.gt(0).all()


def test_purged_validation_is_strictly_after_train_labels():
    p=a.training('2016-12-31',22)
    train=p.loc[p.tp.dt.year.lt(2016)];val=p.loc[p.tp.dt.year.eq(2016)&p.date.dt.year.eq(2016)]
    assert train.tp.max()<val.date.min()
    old=p.loc[p.tp.dt.year.eq(2016)]
    assert old.date.min()<train.tp.max()


def test_optimizer_ridge_gradient():
    rng=np.random.default_rng(42);n=500
    p=pd.DataFrame({c:rng.normal(size=n) for c in a.BASE+['am','pm']})
    p['B']=.001;p['y']=.001*np.exp(.3*p.d1);p['tp']=pd.date_range('2014-01-01',periods=n);p['ticker']='T0'
    model=a.fit(p,['am','pm'],66)
    assert model['grad']<1e-7 and model['count']==n
    assert np.isfinite(a.signal(p,model)).all()


def test_removal_registry_has_exact_ir_2015_action():
    p=pd.read_csv('data/corporate_actions.csv',parse_dates=['date'])
    actions=p.loc[p.date.dt.year.lt(2016)&p.status.eq('applied')&p.factor.notna()&p.factor.ne(1)]
    assert actions[['ticker','date','factor']].to_dict('records')==[{'ticker':'IRAO','date':pd.Timestamp('2015-01-20'),'factor':100.}]

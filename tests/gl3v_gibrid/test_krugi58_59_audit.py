"""Global analytic lower bounds, without assuming QLIKE convex in levels."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug58_59 as author
spec=importlib.util.spec_from_file_location('audit5859',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi58_59.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def sample():
    rng=np.random.default_rng(42)
    p=pd.concat([pd.DataFrame(dict(ticker=str(i),date=pd.to_datetime(['2019-01-03','2019-01-04','2020-01-03','2020-01-04']),rv=rng.lognormal(-8,1,4))) for i in range(17)],ignore_index=True)
    return p,rng.lognormal(-8,1,(len(p),58))


def test_independent_equivalent_minorants():
    p,x=sample()
    for (name,matrix),(label,own) in zip(author.minorants(x/p.rv.to_numpy()[:,None]),audit.minorants(x,p.rv)):
        assert name==label
        np.testing.assert_allclose(matrix,own,rtol=1e-11,atol=1e-12)


@pytest.mark.parametrize('n',[58,59])
def test_independent_grouped_result_and_year_aware_count(n):
    p,x=sample();actual=list(author.bounds(p,x,n));expected=list(audit.grouped_bounds(p,x,n))
    for (name,value,count),(label,result,groups) in zip(actual,expected):
        assert name==label and count==groups==(4 if n==58 else 34)
        np.testing.assert_allclose(value,result,rtol=1e-12,atol=1e-13)


@pytest.mark.parametrize('n',[58,59])
def test_bound_never_exceeds_a_valid_shared_weight_mixture(n):
    p,x=sample();rng=np.random.default_rng(123)
    groups=list(p.groupby('date').indices.values()) if n==58 else list(p.groupby(['ticker',p.date.dt.year,p.date.dt.month]).indices.values())
    result={name:value for name,value,_ in author.bounds(p,x,n)}
    weight=1/(17*p.groupby('ticker').ticker.transform('size').to_numpy())
    for _ in range(10):
        prediction={k:np.zeros(len(p)) for k in ('A','G','H')}
        for indices in groups:
            w=rng.dirichlet(np.ones(58))
            prediction['A'][indices]=x[indices]@w
            prediction['G'][indices]=np.exp(np.log(x[indices])@w)
            prediction['H'][indices]=1/((1/x[indices])@w)
        for kind,f in prediction.items():
            ratio=p.rv.to_numpy()/f;loss=np.sum(weight*(ratio-1-np.log(ratio)))
            assert result[kind]<=loss+1e-11


@pytest.mark.parametrize('n',[58,59])
def test_identical_forecasts_give_exact_point_loss(n):
    p,x=sample();x=np.repeat((p.rv.to_numpy()*1.3)[:,None],58,axis=1)
    expected=1/1.3+np.log(1.3)-1
    for _,value,_ in author.bounds(p,x,n):np.testing.assert_allclose(value,expected,rtol=0,atol=1e-13)


def test_unequal_paper_counts_use_period_weights_not_row_mean():
    p,_=sample();p=p.drop(index=[0,1]).reset_index(drop=True)
    ratio=np.where(p.ticker.eq('0'),10.,1.3)
    x=np.repeat((p.rv.to_numpy()*ratio)[:,None],58,axis=1)
    point=1/ratio+np.log(ratio)-1
    expected=pd.Series(point).groupby(p.ticker).mean().mean()
    assert abs(expected-np.mean(point))>1e-3
    for n in (58,59):
        for _,value,_ in author.bounds(p,x,n):np.testing.assert_allclose(value,expected,rtol=0,atol=1e-13)

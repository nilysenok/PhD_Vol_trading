from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit177',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi177_179.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample():
    return pd.DataFrame({'ticker':['A','A','B'],'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-02']),
      'tp':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-05']),
      'A':[1.,2.,3.],'K':[2.,3.,4.],'L':[3.,4.,5.],'M':[2.,2.,2.],'C':[1.5,1.5,1.5],'D':[1.,1.,1.],
      'H152_P22':[7.,8.,9.],'rv':[10.,8.,.1]})


def test_expert_formulas_and_base_prior_without_history():
    p=sample();F=a.experts(p)
    np.testing.assert_array_equal(F[:,0],p.H152_P22)
    np.testing.assert_allclose(F[:,1],p.C*(p.M*p.A+p.D))
    for n in (177,178,179):
        forecast,w=a.mixture(p,F,n,5)
        np.testing.assert_allclose(w[:2],np.tile(a.PRIOR,(2,1)))
        np.testing.assert_allclose(forecast[:2],np.sum(F[:2]*a.PRIOR,axis=1))


def test_exact_one_mature_loss_difference_and_market_shrinkage():
    p=sample().iloc[:2].copy();p['date']=pd.to_datetime(['2020-01-01','2020-01-04']);F=a.experts(p)
    ratio=p.rv.iloc[0]/F[0];loss=ratio-1-np.log(ratio);d=loss[1:]-loss[0]
    for n in (177,178,179):
        dd=np.tanh(d) if n==179 else d
        numerator=dd if n==177 else 6*dd
        z=numerator/np.sqrt(5+dd*dd)
        logits=np.log(a.PRIOR)-np.r_[0,z];prob=np.exp(logits-logits.max());prob/=prob.sum()
        _,w=a.mixture(p,F,n,5);np.testing.assert_allclose(w[1],prob)


def test_simultaneous_and_future_outcomes_excluded():
    p=sample();p['date']=pd.Timestamp('2020-01-04');F=a.experts(p)
    altered=p.copy();altered.loc[altered.tp.ge('2020-01-04'),'rv']*=1e6
    for n in (177,178,179):
        for k in (5,22,63):
            left=a.mixture(p,F,n,k);right=a.mixture(altered,F,n,k)
            np.testing.assert_array_equal(left[0],right[0]);np.testing.assert_array_equal(left[1],right[1])


def test_equal_experts_keep_prior_and_future_inputs_do_not_change_today():
    p=sample();p['date']=pd.to_datetime(['2020-01-04','2020-01-06','2020-01-06'])
    equal=np.full((3,3),2.)
    for n in (177,178,179):
        forecast,w=a.mixture(p,equal,n,22);np.testing.assert_allclose(w,np.tile(a.PRIOR,(3,1)));np.testing.assert_allclose(forecast,2.)
        changed=p.copy();changed.loc[changed.date.gt('2020-01-04'),['A','K','M','C','D','H152_P22']]*=100
        left=a.mixture(p,a.experts(p),n,22);right=a.mixture(changed,a.experts(changed),n,22)
        np.testing.assert_array_equal(left[0][:1],right[0][:1]);np.testing.assert_array_equal(left[1][:1],right[1][:1])

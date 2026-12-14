from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit237',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi237_239.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample():
    p=pd.DataFrame({'ticker':['A','A','B'],'date':pd.to_datetime(['2020-01-01','2020-01-04','2020-01-06']),
       'tp':pd.to_datetime(['2020-01-03','2020-01-06','2020-01-08']),
       'M':[1.,2.,1.],'C':[1.,.5,2.],'K':[3.,1.,2.],'L':[2.,2.,2.],'D':[.5,.5,.5],
       'w':[.2,.3,.4],'state':[1,2,4],'rv':[5.,1.,2.]})
    p['F']=p.C*(p.M*(p.w*p.K+(1-p.w)*p.L)+p.D)
    return p


def test_exact_basis_and_derivative_scale():
    p=sample()
    for n in (237,238,239):
        derivative,basis,x=a.design(p,n)
        np.testing.assert_allclose(derivative,p.C*p.M*(p.K-p.L)/p.F)
        np.testing.assert_allclose(x,derivative[:,None]*basis)
        if n==238:np.testing.assert_array_equal(basis,[[1,1,0],[1,0,1],[1,0,0]])
        if n==239:np.testing.assert_allclose(basis[:,1],p.D/(p.M*p.L+p.D))


def test_unscaled_basis_weight_update_and_bounds():
    p=sample();_,basis,_=a.design(p,237)
    beta=np.array([[2.,0,0],[-2.,0,0],[.1,0,0]])
    W,f=a.apply(p,basis,beta)
    np.testing.assert_array_equal(W,[1.,0.,.5])
    np.testing.assert_allclose(f,p.C*(p.M*(W*p.K+(1-W)*p.L)+p.D))
    W,f=a.apply(p,basis,np.zeros((3,3)));np.testing.assert_array_equal(W,p.w);np.testing.assert_allclose(f,p.F)


def test_zero_disagreement_keeps_forecast_and_calendar_part():
    p=sample();p['K']=p.L;p['F']=p.C*(p.M*p.L+p.D)
    for n in (237,238,239):
        derivative,basis,x=a.design(p,n);np.testing.assert_array_equal(derivative,np.zeros(3))
        W,f=a.apply(p,basis,np.full((3,3),2.));np.testing.assert_allclose(f,p.F)
        np.testing.assert_allclose(f-p.C*p.D,p.C*p.M*p.L)


def test_future_targets_and_inputs_do_not_change_today():
    p=sample();changed=p.copy();changed.loc[changed.tp.ge('2020-01-04'),'rv']*=1e6
    changed.loc[changed.date.gt('2020-01-04'),['M','C','K','L','D','F']]*=100
    for n in (237,238,239):
        _,basis,x=a.design(p,n);_,other,xx=a.design(changed,n)
        for k in (5,22,63):
            _,beta=a.old.old.regression(p,x,k);_,bb=a.old.old.regression(changed,xx,k)
            before=a.apply(p,basis,beta);after=a.apply(changed,other,bb)
            np.testing.assert_array_equal(before[0][1:2],after[0][1:2]);np.testing.assert_array_equal(before[1][1:2],after[1][1:2])

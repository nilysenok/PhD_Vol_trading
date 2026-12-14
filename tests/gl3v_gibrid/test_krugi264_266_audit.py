from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit264',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi264_266.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample():
    return pd.DataFrame({'ticker':['A','A','B'],'date':pd.to_datetime(['2020-01-01','2020-01-04','2020-01-06']),
       'tp':pd.to_datetime(['2020-01-03','2020-01-06','2020-01-08']),
       'F':[2.,2.,2.],'C':[1.,1.,1.],'Dplus':[1.,0.,2.],'Dminus':[0.,1.,2.],'rv':[4.,8.,.1]})


def test_exact_channels_and_h1_zero_shift_risk():
    p=sample()
    for n,expected in [(264,[.5,0,1]),(265,[0,.5,1]),(266,[.25,.25,1])]:
        A,x=a.design(p,n);np.testing.assert_allclose(A,expected)
        np.testing.assert_allclose(x,np.column_stack([A/(1+A),np.log1p(A),np.minimum(A,1)]))
    #Dminus can be positive for h1/s0 while Dplus is zero; only265 sees it.
    assert a.design(p,264)[0][1]==0 and a.design(p,265)[0][1]>0


def test_nonnegative_cap_and_no_change_at_zero_A_even_with_large_coefficients():
    p=sample();_,x=a.design(p,264)
    B,F=a.apply(p,x,np.full((3,3),-10.));np.testing.assert_array_equal(B,np.zeros(3));np.testing.assert_array_equal(F,p.F)
    B,F=a.apply(p,x,np.full((3,3),10.));np.testing.assert_array_equal(B[[0,2]],np.full(2,np.log(2)))
    np.testing.assert_array_equal(F[1:2],p.F.to_numpy()[1:2]);np.testing.assert_allclose(F[[0,2]],4.)


def test_future_targets_and_neighbor_inputs_do_not_change_today():
    p=sample();changed=p.copy();changed.loc[changed.tp.ge('2020-01-04'),'rv']*=1e6
    changed.loc[changed.date.gt('2020-01-04'),['Dplus','Dminus','F']]*=100
    for n in (264,265,266):
        _,x=a.design(p,n);_,xx=a.design(changed,n)
        for k in (5,22,63):
            _,beta=a.old.old.old.regression(p,x,k);_,other=a.old.old.old.regression(changed,xx,k)
            before=a.apply(p,x,beta);after=a.apply(changed,xx,other)
            np.testing.assert_array_equal(before[0][1:2],after[0][1:2]);np.testing.assert_array_equal(before[1][1:2],after[1][1:2])

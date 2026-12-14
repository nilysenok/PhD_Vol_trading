from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit213',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi213_215.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample():
    return pd.DataFrame({'ticker':['A','B','A'],'date':pd.to_datetime(['2020-01-01','2020-01-01','2020-01-04']),
      'tp':pd.to_datetime(['2020-01-02','2020-01-02','2020-01-05']),'F':[1.,1.,1.],'rv':[2.,3.,1.]})


def test_exact_weighted_normal_equations_before_sums():
    p=sample();x=np.array([[1.,.5,0.],[.2,0.,1.],[.3,.1,.4]])
    for n,wg,wl in [(213,.5,1.),(214,.2,.2),(215,.1,.2)]:
        H=wg*(np.outer(x[0],x[0])+np.outer(x[1],x[1]));g=wg*(x[0]+2*x[1])
        common=np.linalg.solve(H+17*np.eye(3),g)
        expected=np.linalg.solve(wl*np.outer(x[0],x[0])+5*np.eye(3),wl*x[0]+5*common)
        B,beta=a.regression(p,x,n,5,5)
        np.testing.assert_allclose(beta[2],expected)
        np.testing.assert_allclose(B[2],np.dot(x[2],expected))


def test_h1_required_identities_and_zero_history():
    p=sample();x=np.array([[1.,.5,0.],[.2,0.,1.],[.3,.1,.4]])
    for k in (5,22,63):
        for n in (213,214,215):
            B,beta=a.regression(p,x,n,1,k)
            np.testing.assert_array_equal(B[:2],[0.,0.]);np.testing.assert_array_equal(beta[:2],np.zeros((2,3)))
        left=a.regression(p,x,214,1,k);right=a.old.old.regression(p,x,k)
        np.testing.assert_allclose(left[0],right[0]);np.testing.assert_allclose(left[1],right[1])
        left=a.regression(p,x,215,1,k);right=a.regression(p,x,213,1,k)
        np.testing.assert_array_equal(left[0],right[0]);np.testing.assert_array_equal(left[1],right[1])


def test_simultaneous_future_fact_mutation_and_missing_paper_weights():
    p=sample();p['date']=pd.Timestamp('2020-01-02');x=np.ones((3,3))
    changed=p.copy();changed['rv']*=1e6
    for n in (213,214,215):
        for h in (1,5,22):
            left=a.regression(p,x,n,h,22);right=a.regression(changed,x,n,h,22)
            np.testing.assert_array_equal(left[0],right[0]);np.testing.assert_array_equal(left[1],right[1])


def test_mature_triples_rolling_history_excludes_tp_equal_date():
    history=pd.DataFrame({'ticker':['A']*25,'tp':pd.date_range('2020-01-01',periods=25),
       'x1':np.arange(25.),'x2':1.,'x3':-1.})
    query=pd.DataFrame({'ticker':['A','A'],'date':pd.to_datetime(['2020-01-01','2020-01-25'])})
    x=a.features(history,query)
    np.testing.assert_array_equal(x[0],[0.,0.,0.]);np.testing.assert_allclose(x[1],[np.arange(2.,24.).mean(),1.,-1.])
    mutated=history.copy();mutated.loc[mutated.tp.ge('2020-01-25'),'x1']=1e6
    np.testing.assert_array_equal(x,a.features(mutated,query))

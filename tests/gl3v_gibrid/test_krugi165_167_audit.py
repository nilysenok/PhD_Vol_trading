from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit165',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi165_167.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample():
    return pd.DataFrame({'ticker':['A','A','B'],'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-02']),
      'tp':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-05']),
      'F':[1.,1.,1.],'rv':[2.,8.,.1]})


def test_feature_forms_and_order():
    J=np.array([.5]);V=np.array([.25]);E=np.array([.1])
    np.testing.assert_array_equal(a.design(J,V,E,165),[[.5,.25,.1]])
    np.testing.assert_allclose(a.design(J,V,E,166),[[.125,.05,.025]])
    np.testing.assert_allclose(a.design(J,V,E,167),[[.45,.225,.1]])


def test_no_history_zero_coefficients_and_features():
    p=sample();x=np.ones((len(p),3))
    B,b=a.regression(p,x,5)
    np.testing.assert_array_equal(B[:2],[0.,0.]);np.testing.assert_array_equal(b[:2],np.zeros((2,3)))
    B,b=a.regression(p,np.zeros_like(x),5)
    np.testing.assert_array_equal(B,np.zeros(len(p)));np.testing.assert_array_equal(b,np.zeros_like(x))


def test_exact_one_mature_row_and_matrix_solve():
    p=sample().iloc[:2].copy();p['date']=pd.to_datetime(['2020-01-01','2020-01-04'])
    x=np.array([[1.,.5,.25],[.5,.25,.1]])
    common=np.linalg.solve(np.outer(x[0],x[0])+17*np.eye(3),x[0])
    expected=np.linalg.solve(np.outer(x[0],x[0])+5*np.eye(3),x[0]+5*common)
    B,b=a.regression(p,x,5)
    np.testing.assert_allclose(b[1],expected)
    np.testing.assert_allclose(B[1],np.dot(x[1],expected))


def test_simultaneous_and_future_outcomes_including_other_paper():
    p=sample();p['date']=pd.to_datetime(['2020-01-04']*3)
    x=np.array([[.2,.1,.4],[.3,.5,.1],[.8,.4,.3]])
    altered=p.copy();altered.loc[altered.tp.ge('2020-01-04'),'rv']*=1e6
    for k in (5,22,63):
        original=a.regression(p,x,k);changed=a.regression(altered,x,k)
        np.testing.assert_array_equal(original[0],changed[0]);np.testing.assert_array_equal(original[1],changed[1])

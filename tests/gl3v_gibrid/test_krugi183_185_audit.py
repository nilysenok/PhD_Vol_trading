from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit183',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi183_185.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample():
    frame=pd.DataFrame({'ticker':['A','A','B'],'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-02']),
       'tp':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-05']),'F':[1.,1.,1.],'rv':[2.,8.,.1]})
    matrix=np.tile(np.linspace(.5,2.,108),(3,1));matrix[:,4]=1.
    return frame,matrix


def test_exact_pool_statistics_and_linear_quantiles():
    frame,matrix=sample()
    for n in (183,184):
        x,lo,hi=a.coordinates(matrix,frame.F.to_numpy(),n)
        probabilities=[0,.5,1] if n==183 else [.1,.5,.9]
        expected=np.quantile(matrix,probabilities,axis=1,method='linear').T
        np.testing.assert_allclose(x,np.clip(np.log(expected),-2,2))
        np.testing.assert_allclose(lo,np.log(matrix.min(axis=1)));np.testing.assert_allclose(hi,np.log(matrix.max(axis=1)))


def test_round_medians_before_global_statistics_and_bounds_all108():
    matrix=np.ones((1,108));matrix[0,:3]=[.01,2.,100.]
    x,lo,hi=a.coordinates(matrix,np.ones(1),185)
    np.testing.assert_allclose(x,[[0.,0.,np.log(2)]])
    np.testing.assert_allclose(lo,[np.log(.01)]);np.testing.assert_allclose(hi,[np.log(100)])


def test_two_clips_and_forecast_stays_in_complete_pool():
    frame,matrix=sample();frame['date']=pd.Timestamp('2020-01-06');frame['rv']=1e10
    for n in (183,184,185):
        x,B,beta=a.final_correction(frame,matrix,n,5)
        forecast=frame.F*np.exp(B)
        assert np.all(forecast>=matrix.min(axis=1)-1e-14) and np.all(forecast<=matrix.max(axis=1)+1e-14)
        assert np.max(abs(B))<=np.log(2)+1e-14


def test_simultaneous_and_future_outcomes_and_future_predictors():
    frame,matrix=sample();frame['date']=pd.to_datetime(['2020-01-04','2020-01-06','2020-01-06'])
    changed=frame.copy();changed.loc[changed.tp.ge('2020-01-04'),'rv']*=1e6
    changed_matrix=matrix.copy();changed_matrix[1:]*=100
    for n in (183,184,185):
        for k in (5,22,63):
            left=a.final_correction(frame,matrix,n,k);right=a.final_correction(changed,changed_matrix,n,k)
            np.testing.assert_allclose(left[1][0],right[1][0],rtol=0,atol=0)
            np.testing.assert_array_equal(left[2][0],right[2][0])

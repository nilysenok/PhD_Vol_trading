from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit189',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi189_191.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample():
    return pd.DataFrame({'ticker':['A','A','B'],'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-02']),
      'tp':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-05']),'F':[1.,1.,1.],'rv':[10.,8.,.1]})


def test_empty_history_and_exact_single_tail():
    p=sample();p['date']=pd.to_datetime(['2020-01-01','2020-01-04','2020-01-04'])
    for n in (189,190,191):
        U,prob,V=a.calibration(p,n,5)
        np.testing.assert_allclose([U[0],prob[0],V[0]],[1.,1/170,0.])
    G=174/171;P=2/171;A=6/18
    U,prob,V=a.calibration(p,189,5)
    np.testing.assert_allclose([U[1],prob[1],V[1]],[(4+5*G)/6,(1+5*P)/6,A])
    U,prob,V=a.calibration(p,190,5);np.testing.assert_allclose(V[1],(6+5*A)/6)


def test_local_tail_other_paper_boundary_and_o_preserved():
    p=pd.DataFrame({'ticker':[str(i) for i in range(13)],'tp':pd.Timestamp('2020-01-02'),'F':1.,'rv':[10.]+[1.]*12})
    terms=a.history_terms(p,191);np.testing.assert_array_equal(terms[0],[4.,1.,6.])
    thin=a.history_terms(p.iloc[:12],191);np.testing.assert_array_equal(thin[0],[4.,0.,0.])
    p.loc[1,'rv']=8.;terms=a.history_terms(p,191);assert terms[0,1]==1 and terms[1,1]==1
    p.loc[2,'rv']=8.;terms=a.history_terms(p,191);np.testing.assert_array_equal(terms[:3,1:],np.zeros((3,2)))
    np.testing.assert_array_equal(terms[:3,0],np.full(3,4.))


def test_strict_four_threshold_and_amplitude_cap():
    p=sample();p['rv']=[4.,4.0001,1000.]
    terms=a.history_terms(p,190)
    assert terms[0,1]==0 and terms[1,1]==1
    np.testing.assert_allclose(terms[:,2],[0,.0001,12])


def test_simultaneous_future_outcomes_and_future_base_inputs():
    p=sample();p['date']=pd.to_datetime(['2020-01-04','2020-01-06','2020-01-06'])
    changed=p.copy();changed.loc[changed.tp.ge('2020-01-04'),'rv']*=1e6
    changed.loc[changed.date.gt('2020-01-04'),'F']*=100
    for n in (189,190,191):
        for k in (5,22,63):
            left=a.calibration(p,n,k);right=a.calibration(changed,n,k)
            for i in range(3):np.testing.assert_array_equal(left[i][:1],right[i][:1])

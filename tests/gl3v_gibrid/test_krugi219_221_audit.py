from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit219',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi219_221.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample():
    return pd.DataFrame({'ticker':['A','A','B'],'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-02']),
       'tp':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-05']),
       'M':[1.,1.,1.],'L':[1.,1.,1.],'D':[1.,1.,1.],'rv':[4.,8.,.1],'state':[1,1,2]})


def test_exact_hierarchy_posterior_and_empty_history():
    p=sample();p['date']=pd.to_datetime(['2020-01-01','2020-01-04','2020-01-04'])
    A,R,n=a.posterior(p)
    np.testing.assert_array_equal([A[0],R[0],n[0]],[1.,1.,0.])
    G=172/171;Gs=(17*G+2)/18;Ui=(22*G+2)/23;expectedA=Ui*Gs/G
    np.testing.assert_allclose([A[1],R[1],n[1]],[expectedA,(22*expectedA+2)/23,1])


def test_reliability_threshold_ramp_and_smooth_curve():
    A=np.full(3,4.);R=np.full(3,9.);n=np.array([0.,5.,10.])
    z,C=a.reliability(A,R,n,219,5);np.testing.assert_array_equal(z,[0,1,1]);np.testing.assert_allclose(C,[2,3,3])
    z,C=a.reliability(A,R,n,220,10);np.testing.assert_allclose(z,[0,.5,1]);np.testing.assert_allclose(C,[2,np.sqrt(6),3])
    z,C=a.reliability(A,R,n,221,5);np.testing.assert_allclose(z,[0,.5,2/3])
    assert (C>=2).all() and (C<=3).all()


def test_no_local_state_observations_means_R_equal_A():
    p=sample();p['date']=pd.Timestamp('2020-01-04');p.loc[1,'state']=7
    A,R,n=a.posterior(p);np.testing.assert_allclose(R[1],A[1]);assert n[1]==0
    for model in (219,220,221):
        for m in (5,22,63):
            _,C=a.reliability(A,R,n,model,m)
            np.testing.assert_allclose(C[1],np.sqrt(A[1]))


def test_future_and_simultaneous_facts_including_other_paper():
    p=sample();p['date']=pd.to_datetime(['2020-01-04','2020-01-06','2020-01-06'])
    changed=p.copy();changed.loc[changed.tp.ge('2020-01-04'),'rv']*=1e6
    changed.loc[changed.date.gt('2020-01-04'),'L']*=100
    left=a.posterior(p);right=a.posterior(changed)
    for j in range(3):np.testing.assert_array_equal(left[j][:1],right[j][:1])
    for model in (219,220,221):
        for m in (5,22,63):
            a1=a.reliability(*left,model,m);a2=a.reliability(*right,model,m)
            np.testing.assert_array_equal(a1[1][:1],a2[1][:1])

from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit150',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi150_152.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample():
    return pd.DataFrame({'ticker':['A','A','B'],'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-02']),
      'tp':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-05']),
      'M':[1.,1.,1.],'L':[1.,1.,1.],'K':[2.,2.,2.],'D':[1.,1.,1.],'rv':[4.,8.,1.],'state':[1,2,5]})


def test_empty_history_and_future_or_simultaneous_facts():
    h=sample();q=h.iloc[[0]].copy();q['date']=pd.Timestamp('2020-01-03')
    for n in (150,151,152):
        w,C=a.adjustments(h,q,n,5);np.testing.assert_array_equal(w,[0.]);np.testing.assert_array_equal(C,[1.])
    q['date']=pd.Timestamp('2020-01-04')
    changed=h.copy();changed.loc[changed.tp.ge(q.date.iloc[0]),'rv']*=1e6
    for n in (150,151,152):
        for k in (5,22,63):
            left=a.adjustments(h,q,n,k);right=a.adjustments(changed,q,n,k)
            np.testing.assert_array_equal(left[0],right[0]);np.testing.assert_array_equal(left[1],right[1])


def test_paper_weight_and_boundaries():
    h=sample().iloc[[0]].copy();q=h.copy();q['date']=pd.Timestamp('2020-01-04')
    #e=2,a=.5,g=.5,H=.25
    W=.5/17.25;expected=(.5+5*W)/5.25
    w,C=a.adjustments(h,q,150,5);np.testing.assert_allclose(w,[expected]);np.testing.assert_array_equal(C,[1.])
    h['rv']=1e10;w,_=a.adjustments(h,q,150,.01)
    assert 0<=w[0]<=1


def test_individual_active_bits_and_rare_state():
    h=sample().iloc[[0]].copy();q=h.copy();q['date']=pd.Timestamp('2020-01-04')
    #same sole active bit: conditional mean equals shrunk paper mean after one further shrink.
    mean=7/6;conditional=(5*mean+2)/6
    w,C=a.adjustments(h,q,151,5);np.testing.assert_array_equal(w,[0.]);np.testing.assert_allclose(C,[conditional/mean])
    q['state']=2 #never observed bit
    _,C=a.adjustments(h,q,151,5);np.testing.assert_array_equal(C,[1.])
    q['state']=0
    _,C=a.adjustments(h,q,151,5);np.testing.assert_array_equal(C,[1.])


def test_hierarchy_exact_case():
    h=sample().iloc[[0]].copy();q=h.copy();q['date']=pd.Timestamp('2020-01-04')
    G=172/171;Gs=(17*G+2)/18;Ui=(5*G+2)/6;B=(5*Ui*Gs/G+2)/6
    _,C=a.adjustments(h,q,152,5);np.testing.assert_allclose(C,[np.sqrt(B)])

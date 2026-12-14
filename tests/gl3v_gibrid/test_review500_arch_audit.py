from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('r500',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/review500_arch.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def test_six_is_keyed_not_row_order():
    f=pd.DataFrame([dict(period=p,h=h,x=i) for i,(p,h) in enumerate((p,h) for p in ('full','T2019') for h in (1,5,22))]).sample(frac=1,random_state=5)
    np.testing.assert_array_equal(a.six(f,'x'),np.arange(6))
    with pytest.raises(AssertionError):a.six(pd.concat([f,f.iloc[:1]]),'x')
    with pytest.raises(AssertionError):a.six(f.iloc[1:],'x')

def test_inclusive_goals_strict_baseline_and_rounding():
    g=a.GOALS.copy();v=np.stack([g,g+1e-14,g-1e-14]);r=a.aggregate(v,g,np.array([[1,1,1],[1,1,0],[1,0,1]]))
    assert r['full3']==2 and r['all6']==2 and r['better6']==1 and r['dm3']==1 and r['unique6']==1
    assert r['test_h22']==2 and r['better_full3']==1 and r['better_test3']==1

def test_joint_targets_not_separate_marginals():
    v=np.tile(a.GOALS,(6,1));v+=.01
    for i in range(6):v[i,i]=a.GOALS[i]
    r=a.aggregate(v,a.GOALS);assert r['all6']==r['full3']==r['better6']==0 and r['test_h1']==r['test_h5']==r['test_h22']==1

def test_missing_distribution_visible_and_worst_retained():
    d=a.describe([1.,2.,100.,np.nan]);assert d==dict(n=4,missing=1,median=2.,min=1.,max=100.)
    assert a.describe([])['missing']==0 and np.isnan(a.describe([])['median'])

def test_repeated_openings_counted_not_unique_rules():
    p=pd.DataFrame(dict(krug=[1,1,2],nomer=[1,2,3]))
    o=pd.DataFrame(dict(krug=[1,1,1,2],period=['full','full','T2019','full'],nakop_pary_full=[1,2,2,3],nakop_pary_T2019=[0,0,1,1]))
    x=a.ledger_counts(p,o,1);assert x['attempts']==2 and x['pairs_full']==2 and x['pairs_T2019']==1 and x['numbers_full']==2
    x=a.ledger_counts(p,o,3);assert x['missing_attempts'] and x['missing_openings'] and x['pairs_full']==0

def test_nonfinite_six_rejected_and_negative_increments_rejected():
    f=pd.DataFrame([dict(period=p,h=h,x=np.nan) for p in ('full','T2019') for h in (1,5,22)])
    with pytest.raises(AssertionError):a.six(f,'x')
    o=pd.DataFrame(dict(krug=[1,2],period=['full','full'],nakop_pary_full=[2,1],nakop_pary_T2019=[0,0]))
    with pytest.raises(AssertionError):a.ledger_counts(pd.DataFrame(dict(krug=[1])),o,1)

def test_contract_keyed_comparison_and_exact_nan():
    own=pd.DataFrame(dict(n=[2,1],value=[np.nan,1.],count=[3,4]))
    a.equal_tables(own,own.iloc[::-1].copy(),['n'],'synthetic')
    bad=own.copy();bad.loc[1,'value']+=1e-10
    with pytest.raises(AssertionError):a.equal_tables(own,bad,['n'],'synthetic')
    bad=own.copy();bad.loc[0,'value']=0.
    with pytest.raises(AssertionError):a.equal_tables(own,bad,['n'],'synthetic')

def test_wrong_key_and_duplicate_contract_rejected():
    f=pd.DataFrame(dict(n=[1,2],value=[3.,4.]))
    with pytest.raises(AssertionError):a.equal_tables(f,pd.concat([f,f.iloc[:1]]),['n'],'synthetic')
    g=f.copy();g.loc[0,'n']=3
    with pytest.raises(AssertionError):a.equal_tables(f,g,['n'],'synthetic')

def test_nested_report_path_and_triplet_range(tmp_path):
    (tmp_path/'krug_29').mkdir();(tmp_path/'krug_29/OTCHET.md').write_text('registered report')
    (tmp_path/'OTCHET_krugi_26_28.md').write_text('triplet report')
    assert a.report_links(tmp_path,29)==['krug_29/OTCHET.md']
    assert a.report_links(tmp_path,27)==['OTCHET_krugi_26_28.md']
    assert a.report_links(tmp_path,30)==[]

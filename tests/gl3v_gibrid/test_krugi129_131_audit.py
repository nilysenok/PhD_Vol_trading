from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit129',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi129_131.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample(ratios):
    return pd.DataFrame({'ticker':[str(i) for i in range(len(ratios))],
        'tp':pd.Timestamp('2015-01-02'),'B':2.,'y':2*np.asarray(ratios)})


def test_common_shock_is_preserved():
    p=sample([100.]*17)
    np.testing.assert_array_equal(a.bounded_targets(p),p.y)


def test_idiosyncratic_jump_capped_relative_to_market():
    p=sample([100.]+[2.]*16)
    expected=p.y.to_numpy();expected[0]=32.
    np.testing.assert_array_equal(a.bounded_targets(p),expected)


def test_incomplete_coverage_and_low_median_use_one():
    p=sample([100.]*11)
    np.testing.assert_array_equal(a.bounded_targets(p),np.full(11,16.))
    p=sample([100.]+[.5]*16)
    assert a.bounded_targets(p)[0]==16.


def test_target_groups_and_self_in_median():
    p=sample([100.]+[1.]*6+[3.]*5) #12 values; median includes first high value.
    assert np.median(p.y/p.B)==2.
    assert a.bounded_targets(p)[0]==32.
    future=p.copy();future['tp']=pd.Timestamp('2016-01-02');future['y']*=1000
    np.testing.assert_array_equal(a.bounded_targets(pd.concat([p,future]))[:len(p)],a.bounded_targets(p))


def test_independent_qlike_optimizer_constant_design():
    p=sample([100.]+[1.]*16)
    for col in a.BASE:p[col]=0.
    p['B']=2.;p['j1']=0.
    model=a.fit(p,['j1'])
    np.testing.assert_allclose(model['beta'][0],np.log(24/17),rtol=1e-8,atol=1e-9)
    np.testing.assert_allclose(model['beta'][1:],0.,atol=1e-12)

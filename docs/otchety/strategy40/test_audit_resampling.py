import numpy as np
import pytest

from audit_resampling import draws, inspect, resample


@pytest.mark.parametrize("value,empty,other",[(1.,False,False),(1.,False,True),
                                              (0.,False,False),(-1.,False,False),(1.,True,False)])
def test_s3_both_bootstrap_outcomes_and_independent_failures(value,empty,other):
    coverage = {label:dict(months=0 if empty else n,series=[value]*n,affected=[not empty]*n)
                for label,n in [('h1',48),('h2',36)]}
    passed = value>0 and not empty
    failures = [] if passed else ['K0_bootstrap']
    if other:
        failures.append('K0_omit_year')
    bootstrap = {k:None if empty else value for k in ('q2','q3','q5','q167')}
    bootstrap.update(empty=10000 if empty else 0,nonpositive=0 if passed else 10000)
    record = dict(controls=dict(K0=dict(coverage=coverage)),fail=failures,insufficient=[],
                  bootstrap=bootstrap,passes_numeric=not failures)
    result = inspect(record,draws())
    assert result['passed']==passed and result['numeric']==(passed and not other)
    with pytest.raises(ValueError,match='missing first statistic'):
        inspect(record,draws(),minimum=True)
    bootstrap['q1']=None if empty else value
    assert inspect(record,draws(),minimum=True)==result
    bootstrap['q1']=value+2
    with pytest.raises(ValueError,match='quantile|empty sample'):
        inspect(record,draws(),minimum=True)
    record['passes_numeric'] = not record['passes_numeric']
    with pytest.raises(ValueError,match='numeric'):
        inspect(record,draws())


def test_s3_wraps_within_each_part_and_drops_inactive_months():
    starts = np.full((10000,12),35,dtype=int)
    values = np.arange(36,dtype=float)
    active = np.ones(36,dtype=bool)
    active[0] = False
    assert (resample(values,active,starts)==18.).all()

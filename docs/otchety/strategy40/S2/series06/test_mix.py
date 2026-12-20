"""A rejected earlier opportunity cannot depend on a later shock."""
import numpy as np
from series04.test_holds import example,Scenario


def test_priority_locks_until_next_date_after_deadline_even_if_unfilled():
    from .rules292 import merge
    from .verify_mix import merged
    p,a=example()
    t=a.copy()
    t[[121,124,125],0]=True
    a[129,0]=True
    x=merge(p,a,t)
    assert np.array_equal(x,merged(p,a,t))
    assert np.flatnonzero(x[:,0]).tolist()==[120,125] and x[120,0]==1 and x[125,0]==2
    a[120,0]=False
    assert merge(p,a,t)[120,0]==2

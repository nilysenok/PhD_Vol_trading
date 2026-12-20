import numpy as np
import pytest

from audit_combination import TARGET, YEARS, decline, exact, separate, windows


def shape(*rows):
    return np.array(rows,dtype='i8')[:,:,None]


def test_simultaneous_drawdown():
    x=shape([0,5,0,6],[1,8,2,12],[0,20,1,-1],[0,0,0,0])
    outcome=separate(x)
    assert outcome['status']=='CERTIFIED'
    verified=exact(x,outcome['intervals'])
    assert verified['witness']==outcome['witness']
    assert verified['annual_cap']<4.4
    assert separate(x,max_iter=1)['status']=='INCONCLUSIVE'


def test_mixed_drawdowns():
    # A and B have losses of 5 at different times. Each recovers to zero before the other starts.
    x=shape([0,-5,0,0,0,10],[0,0,0,-5,0,10])
    result=separate(x)
    assert len(result['intervals'])==2 and result['status']=='CERTIFIED'
    assert abs(result['ratio']-float(4/YEARS))<1e-10
    assert exact(x,[(1,[(0,1)])]) is None


def test_individual_failure_not_closed_under_combination():
    x=shape([0,5,0,10],[0,-5,0,10])
    assert separate(x[:1])['status']==separate(x[1:])['status']=='CERTIFIED'
    assert separate(x)['status']=='INCONCLUSIVE'
    assert separate(shape([0,1,2]))['status']=='INCONCLUSIVE'


def test_boundary_does_not_exclude():
    x=shape([0,-TARGET.denominator,TARGET.numerator])
    assert exact(x,[(1,[(0,1)])]) is None
    assert separate(x)['status']=='INCONCLUSIVE'


def test_unequal_intervals():
    c=np.array([[4,4],[8,0],[1,7]],dtype='i8')
    assert windows(c)==((1,2),(0,1))
    assert decline(c[None],windows(c)).tolist()==[11]
    assert exact(c[None],[(10**22,windows(c))])['mass']==10**22


@pytest.mark.parametrize('bad',[[],[(1,[])],[(0,[(1,2)])],[(-1,[(1,2)])],
                                [(1,[(2,1)])],[(1,[(0,3)])],[(0.3,[(1,2)])]])
def test_broken_proof(bad):
    with pytest.raises((ValueError,RuntimeError,AssertionError)):
        exact(shape([0,7,2]),bad)

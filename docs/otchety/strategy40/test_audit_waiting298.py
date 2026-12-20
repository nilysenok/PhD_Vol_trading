import numpy as np
import pytest

from audit_waiting298 import components, ledgers_match, support


def sample():
    rows = np.zeros(3,dtype=[(k,'i8') for k in ('day','j','q','posted','sell','net')]+
                    [(k,'f8') for k in ('o','x','guard')]+[('over_in','?'),('over_out','?')])
    rows['day'] = [0,1,2]
    rows['posted'] = rows['q'] = [1,2,3]
    rows['o'],rows['x'],rows['guard'],rows['sell'] = 1.,10.,20.,224
    return [rows.copy() for _ in range(4)]


def test_equal_units_and_exclusions():
    books,shift = sample(),sample()
    books[1]['o'] = 2.
    shift[1]['o'] = 3.
    shift[2]['posted'][2] = shift[2]['q'][2] = 1
    shift[3]['q'][0] = 0
    shift[1]['over_out'][1] = True
    late = np.array([False,False,True])
    s = support(dict(base=(books,0),late=(shift,0)),late)
    assert s['all']['count']==[1,1]
    assert s['all']['effects']['base']['A']==[-200,-100]
    assert s['clean']['effects']['late']['A']==[0,-200]
    assert s['clean']['count']==[0,1]


def test_skips_on_both_sides():
    t,a,_,_ = sample()
    t['q'][0],a['q'][1] = 0,0
    t['net'],a['net'] = [0,-54,70],[36,0,40]
    v = components(a,t,0,np.array([False,False,True]))
    assert v['plus']==[36,0] and v['minus']==[-54,0]
    assert v['size']==[0,-30] and v['net']==[90,-30]


@pytest.mark.parametrize('field,value',[('j',6),('posted',12),('guard',.5),('sell',222),('x',11.)])
def test_tampering(field,value):
    books = sample()
    ledgers_match(books)
    books[2][field][1] = value
    with pytest.raises(ValueError):
        ledgers_match(books)


def test_cohort_mismatch():
    base,late = sample(),sample()
    late[2]['day'][0] += 1
    with pytest.raises(ValueError,match='cohort'):
        support(dict(base=(base,2),late=(late,2)),np.array([False,False,True]))

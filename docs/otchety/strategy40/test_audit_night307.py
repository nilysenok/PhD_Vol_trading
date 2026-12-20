import numpy as np
import pytest

from audit_night307 import ROUTE, check_sales, ordered, steps
from audit_selection307 import decompose


def sample():
    a = np.zeros(3,dtype=[(k,'i8') for k in ('trigger_day','j','day','q','lot','sell')]+
                 [(k,'f8') for k in ('x','o')]+[('over_in','?'),('over_out','?'),('status','U8')])
    a['trigger_day'] = a['day'] = [0,1,1]
    a['j'] = [0,0,1]
    a['q'],a['lot'],a['x'],a['sell'] = 6,3,200.,224
    group = {}
    for i,k in enumerate(ROUTE):
        b = a.copy()
        b['o'] = 90+i
        if k in 'ABC':
            b['day'] += 1
            b['sell'] -= 54
        group[k] = b
    return group


def test_key_includes_original_day():
    g = sample()
    check_sales(g['T'], ordered(g['A'][::-1]))
    g['A']['trigger_day'][0] = 1
    with pytest.raises(ValueError,match='duplicate'):
        ordered(g['A'])


@pytest.mark.parametrize('bad',['j','trigger_day','x','sell','day'])
def test_clock_or_price_change(bad):
    g = sample()
    g['C'][bad][0] += 1
    with pytest.raises(ValueError):
        check_sales(g['U'],g['C'])


def test_one_missing_leg_and_common_lot():
    g,h = sample(),sample()
    h['U']['q'][0] = 0
    h['T']['over_out'][1] = True
    h['A']['q'][2],h['A']['lot'][2] = 8,4
    result = steps(dict(base=(g,0),late=(h,0)),np.array([False,True,True]))
    assert result['all']['count']==[0,2]
    # Six shares cost 24 roubles more and the rounded fee rises from 27 to 28 kopeks.
    assert result['all']['effects']['base']['TC']==[0,-4802]
    assert result['lots']['count']==[0,1]
    assert result['lots']['effects']['late']['TC']==[0,-2401]
    assert result['clean']['count']==[0,0]
    assert result['clean']['effects']['base']['UA']==[0,0]


def test_one_missing_order_per_signal_even_with_two_refusals():
    g,h = sample(),sample()
    h['U']['q'][0] = h['A']['q'][0] = 0
    h['U']['status'][0],h['A']['status'][0] = 'guard','no_open'
    h['C']['q'][2] = 3
    out = decompose(g,h,np.array([False,True,True]))
    assert out['lost']==out['reasons']['U.guard A.no_open']==dict(count=[1,0],cents=[-2401,0])
    # At 2 bp, 270.054 and 282.0564 round to 270.05 and 282.06 before equal fees.
    assert out['lowered']==[0,1] and out['matched']==[0,-3602]

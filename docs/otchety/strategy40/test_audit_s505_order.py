from fractions import Fraction

import pytest

from audit_s505_order import EXPECTED, records, relations


def test_synthetic_is_never_an_ordinary_pass():
    rows=records()
    assert len(rows)==288 and sum(v['edge'] for v in rows)==69
    assert {(v['a'],v['b']) for v in rows if v['signs']!=v['other_signs']}==set(EXPECTED)
    with pytest.raises(ValueError,match='coordinate difference'):
        relations(rows)


def test_same_sign_different_amount_cannot_replace_the_discrepancy():
    rows=records()
    r=next(v for v in rows if (v['a'],v['b'])==('A','B'))
    r['author'][1]=str(Fraction(r['author'][1])*2)
    with pytest.raises(ValueError,match='coordinate difference'):
        relations(rows,EXPECTED)


def test_valid_reverse_is_not_enough():
    rows=records()
    for r in rows:
        if {r['a'],r['b']}=={'A','B'}:
            r['author'][2]=str(Fraction(r['author'][2])*2)
    with pytest.raises(ValueError,match='triangle'):
        relations(rows,EXPECTED)


@pytest.mark.parametrize('bad',['edge','sign','duplicate'])
def test_s505_order_tamper(bad):
    rows=records()
    if bad=='edge':
        rows[0]['edge']=not rows[0]['edge']
    elif bad=='sign':
        rows[0]['other_signs'][0]=7
    else:
        rows[1]=rows[0]
    with pytest.raises(ValueError):
        relations(rows,EXPECTED)

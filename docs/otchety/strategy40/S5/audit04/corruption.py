"""Reject silent changes to aggregate signs, annual contributions and graph orientation."""
from decimal import Decimal as D
import pytest
from audit04.aggregate import FIX,load,compare,edges,conditional


def mock():
    return load('matrix',FIX['matrix'])


def test_distinguish_arithmetic_zero():
    t=mock()
    sample=next(q for q in t['support'] if not q['agreement'] and q['exact_sign']==0)
    conditional(sample)
    assert sample['sign']!=0 and sample['exact_num']=='0'
    with pytest.raises(AssertionError):
        conditional(dict(sample,agreement=True))
    with pytest.raises(AssertionError):
        conditional(dict(sample,exact_num='1'))
    with pytest.raises(AssertionError):
        conditional(dict(sample,prefix_yes='1'))


def test_no_imputed_contrast():
    cash=load('cash',FIX['cash'])
    sample=cash['support'][0]
    assert sample['weight']==0
    conditional(sample)
    with pytest.raises(AssertionError):
        conditional(dict(sample,contrast=D(0),num='0',den='1',sign=0))


def test_order_not_only_graph():
    t=mock()
    edges(t,'matrix')
    row=next(x for x in t['dominance'] if not x['edge'] and x['sign_days']==0)
    row['independent_days']='1/10000000000000000'
    with pytest.raises(AssertionError):
        edges(t,'matrix')


def test_missing_body():
    t=mock()
    row=next(q for q in t['differences'] if q['part']=='R')
    row['gross']+=D('1e-8')
    with pytest.raises(AssertionError):
        compare(t,'matrix')


def test_cannot_swap_years():
    t=mock()
    row=next(q for q in t['exclusions'] if q['net'] and q['excluded']=='2015')
    row['excluded']='2019'
    with pytest.raises(AssertionError):
        compare(t,'matrix')


def test_change_in_funding():
    t=mock()
    row=next(q for q in t['clock'] if q['book']=='E_T')
    row['funding']+=D('0.01')
    with pytest.raises(AssertionError):
        compare(t,'matrix')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    for test in (test_distinguish_arithmetic_zero,test_no_imputed_contrast,test_order_not_only_graph,
                 test_missing_body,test_cannot_swap_years,test_change_in_funding):
        test()
        print(test.__name__,'PASS')

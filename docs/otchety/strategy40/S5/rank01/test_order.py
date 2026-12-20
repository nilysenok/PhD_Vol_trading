from copy import deepcopy
from itertools import permutations
import numpy as np
import pandas as pd
import pytest
from rank01.demo import witness,edge,demonstrate
from rank01.order import audit,verdict,blocks,RANK,SELECT


def test_known_inversion():
    r,a,b = witness()
    first,second = [q['trades'].rezultat.to_numpy() for q in (a,b)]
    assert first[1]==first[2] and second[1]<second[2]
    result = audit(a,b)
    assert result['changed_bars']==result['changed_ids']==2
    assert result['same_price_ratio']==1 and result['maximum_span']<1.e-16
    assert result['selected_order_delta']==0 and result['boundaries_separated']
    assert verdict(result)=='PERMUTATION'
    assert audit(r,a,True)['checked_key_duration']


def test_cut_rejects_even_small_inversion():
    r,a,b = witness(90,104)
    result = audit(a,b)
    assert result['maximum_span']<1.e-16 and result['edges']['5']['cross']==1
    assert result['selected_order_delta']==1 and not result['boundaries_separated']
    assert verdict(result)=='STOP_REMOVAL'


def test_exact_and_ulp_ties():
    records = demonstrate()
    assert records['tie']['edges']['5']['author']['equal']
    assert verdict(records['tie'])=='STOP_BOUNDARY'
    assert verdict(records['cross'])=='STOP_REMOVAL'
    above = edge(np.nextafter(1.,2.))
    assert verdict(audit(above,above))=='STOP_BOUNDARY'


@pytest.mark.parametrize('key',['barov','cena_vhoda','vhod','vyhod','rezultat','trade_id'])
def test_change_even_consistent_inside_role(key):
    a = witness()[0]
    b = deepcopy(a)
    for k in ('trades',RANK,SELECT):
        rows = b[k]
        increment = pd.Timedelta(minutes=1) if key in ('vhod','vyhod') else 1
        rows.loc[rows.trade_id==0,key] += increment
    with pytest.raises(ValueError):
        audit(a,b)


@pytest.mark.parametrize('fault',['duplicate','reorder','removed','stamp','rank','bars'])
def test_tampering(fault):
    a = witness()[0]
    b = deepcopy(a)
    if fault=='duplicate':
        b['trades'].at[1,'vhod'] = b['trades'].at[0,'vhod']
    if fault=='reorder':
        b[RANK].iloc[[1,2]] = b[RANK].iloc[[2,1]].to_numpy()
        b[RANK]['rank'] = [1,2,3]
    if fault=='removed':
        b[RANK].at[2,'removed'] = True
    if fault=='stamp':
        b[SELECT].at[0,'deduction_day'] += pd.Timedelta(days=1)
    if fault=='rank':
        b[RANK].at[0,'rank'] = 2
    if fault=='bars':
        b[RANK].at[1,'barov'] += 1
    with pytest.raises(ValueError):
        audit(a,b)


def test_all_permutations():
    for n in range(7):
        for p in permutations(range(n)):
            parts = blocks(np.array(p,dtype=int))
            for k in range(n+1):
                assert bool(set(range(k))-set(p[:k]))==any(a<k<b for a,b in parts)

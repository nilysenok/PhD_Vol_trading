from fractions import Fraction
from itertools import product
import pytest

from peer606.masks import annual, grouped, ident, quantize, reconstruct, signed_square, signs
from peer606.universe import STAT_KEYS, YEARS


def invented():
    return {(*k,'Y',str(y)):dict(active=str(y in YEARS[k[2]]),
            effect=str(1e-12*(y-2014)) if y in YEARS[k[2]] else '')
            for k,y in product(STAT_KEYS, range(2015,2022))}


def test_order_tie():
    p = signs((2,1,-1,3))
    assert p.u[0:4] == (5,1,3,-1) and p.u[15] == -5
    assert p.d == 15
    assert p.displayed(0) == pytest.approx(5/15**.5)
    assert p.scores[3] == Fraction(-1,15)
    assert signed_square(-1,2) < signed_square(-1,3) < signed_square(0,0)
    assert signed_square(3,9) == signed_square(1,1)
    assert signed_square(10**30+1, 10**60) > signed_square(1,1)
    with pytest.raises(ValueError):
        signed_square(1,0)


def test_ties_to_even():
    # 10**12 = 4096 * 244140625, so these binary inputs are exact half-integers.
    assert quantize(1/8192)==122070312
    assert quantize(3/8192)==366210938
    assert quantize(-3/8192)==-366210938


def test_groups():
    assert grouped((1,-1,2,-3,4,0,1), 'B4') == (0,-1,4,1)
    assert signs((0,0,0,0)).displayed(5) is None


@pytest.mark.parametrize('grid', ['B4','B7'])
def test_all_masks(grid):
    vals = annual(invented())
    family = reconstruct(vals, grid)
    length = 128 if grid=='B7' else 16
    assert len(family.leaders) == length and set(family.holm.values()) == {length}
    for key, path in family.paths.items():
        expected = 4 if grid == 'B4' else 8 if key[2]=='R1' else 16
        assert family.n[key] == expected
        q = grouped(vals[key], grid)
        for mask, u in enumerate(path.u):
            assert u == sum((-1 if (mask>>j)&1 else 1)*x for j,x in enumerate(q))
            assert family.paths[family.leaders[mask]].scores[mask] >= path.scores[mask]


def test_empty_and_ties():
    x = reconstruct(dict.fromkeys(STAT_KEYS, (0,)*7), 'B7')
    assert set(x.leaders) == {min(STAT_KEYS, key=ident)}
    assert set(x.n.values()) == set(x.nmax.values()) == {128}


def test_outside_part():
    d = invented()
    row = d[(*STAT_KEYS[0], 'Y','2021')]
    row['effect'] = '1e-300'
    with pytest.raises(ValueError):
        annual(d)
    row['effect'] = '0'
    row['active'] = 'True'
    with pytest.raises(ValueError):
        annual(d)
    bad = dict.fromkeys(STAT_KEYS, (1,)*7)
    with pytest.raises(ValueError):
        reconstruct(bad, 'B4')

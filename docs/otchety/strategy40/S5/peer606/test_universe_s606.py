from collections import Counter
import pytest

from peer606.universe import (
    TABLES, COUNTS, full_keys, BOOKS, D_KEYS, STAT_KEYS, ALL_PAIRS, PRIMARY, EXTRA,
    MORNING, support_keys, typed_key, arrange, YEARS, REF,
)


def test_comparison_sets():
    assert len(BOOKS) == len(set(BOOKS)) == 25
    assert len(PRIMARY) == 31 and len(EXTRA) == 12
    assert len(set(ALL_PAIRS)) == 43 and len(set(MORNING)) == 52
    assert set(ALL_PAIRS) - set(MORNING) == set(REF)
    assert len(D_KEYS) == 24 and len(STAT_KEYS) == 124
    assert sum(18 + len(YEARS[part]) for a,b,part in D_KEYS) == 516
    assert sum(24 - 17 - len(YEARS[part]) for a,b,part,m in STAT_KEYS) == 434
    assert len(TABLES) == 39


def test_each_set():
    for name, grid in full_keys().items():
        keys = list(grid)
        assert len(keys) == len(set(keys)) == COUNTS[name]


def test_nested_and_two_sided():
    groups = list(support_keys())
    assert Counter(a[-1] for a, b, p, k in groups) == {'A':86,'B':102,'C':102}
    assert ('A','T','R1','bought_left') in groups
    assert ('E_C','E_T','R2','left') in groups
    assert ('B','T','R1','bought_inside') in groups
    assert ('E_C','E_CU','R2','D_right') in groups
    assert ('E_A','REF','R2','added') in groups
    assert ('E_A','TIME','R1','prompt') in groups


def test_keep_labels():
    assert typed_key('S', {'i':'0.0','p':'10'}) == (0,10)
    assert typed_key('V', {'a':'3','b':'2.0','p':'1.0','kind':'exit'}) == (3,2,1,'exit')
    assert typed_key('days', {'p':'B','field':'vol','key':'NA'}) == ('B','vol','NA')
    assert typed_key('matched', {'a':'E_B','control':'E_RH','part':'R1','b':'-0.1'}) == (
        'E_B','E_RH','R1')
    with pytest.raises(ValueError):
        typed_key('O', {'i':'17.5','j':'18','part':'R2'})


def test_all_structural_keys():
    grids = full_keys()
    invented = {}
    for table, fields in TABLES.items():
        fields = fields.split()
        keys = grids[table] if table in grids else (
            (n,) * len(fields) for n in range(COUNTS.get(table, 1)))
        invented[table] = [dict(zip(fields, map(str, key))) for key in keys]
    assert len(arrange(invented)['masks']) == 17856
    invented['masks'][0]['mask'] = '128'
    with pytest.raises(ValueError, match='missing, extra'):
        arrange(invented)
    invented['masks'][0]['mask'] = '0'
    invented['O'][0]['part'] = 'R3'
    with pytest.raises(ValueError, match='missing, extra'):
        arrange(invented)
    invented['O'][0]['part'] = 'R1'
    invented['scores'][0] = invented['scores'][1]
    with pytest.raises(ValueError, match='duplicated key'):
        arrange(invented)

"""Preserve null contrasts, exact signs, closure of the graph and numeric bar bodies."""
from copy import deepcopy

import pytest

from audit_s504_study import BASE, DIR, WITNESS, lines, read, relations
from audit_s504_totals import PUBLISHED, audit, contrast, flows, table


def example(mode,k):
    folder=BASE/('published504_'+mode+'_01')
    spec=lines(read(folder.with_suffix('.jsonl'),PUBLISHED[mode]))[-1]['files'][k]
    return table(folder,k,spec)[0]


def test_s504_aggregate_cohort():
    audit()


def test_s504_no_support_is_not_zero():
    r=example('cash','support')[0]
    assert contrast(r) is None
    with pytest.raises(ValueError,match='empty result'):
        contrast(dict(r,contrast=0))


def test_s504_sign_changes_and_zero():
    rows=example('matrix','support')
    r=next(r for r in rows if r['agreement'] is False)
    assert contrast(r) is False and r['exact_sign']==0
    with pytest.raises(ValueError,match='agreement'):
        contrast(dict(r,agreement=True))
    with pytest.raises(ValueError,match='posting effects'):
        contrast(dict(r,prefix_no='1'))
    with pytest.raises(ValueError,match='ratio'):
        contrast(dict(r,exact_sign=1))


def test_s504_graph_catches_inconsistent_positive_distance():
    graph=lines(read(DIR/'study504_matrix_01.jsonl',WITNESS['matrix']))[-1]['graph']
    corrupted=deepcopy(graph)
    edge=next(r for r in corrupted if r['signs'][0]==1 and 'Q' not in (r['a'],r['b']))
    reverse=next(r for r in corrupted if (r['b'],r['a'])==(edge['a'],edge['b']))
    edge['independent'][0]='999'
    reverse['independent'][0]='-999'
    with pytest.raises(ValueError,match='triangle'):
        relations(corrupted)


def test_s504_bar_return_reconstructed_from_slices():
    slices=example('matrix','slices')
    diffs=example('matrix','differences')
    target=next(r for r in slices if r['book']==diffs[0]['b'] and r['label']=='R')
    assert isinstance(target['b'],float)
    target['b']+=1e-6
    with pytest.raises(ValueError,match='gross or net'):
        flows(slices,diffs)

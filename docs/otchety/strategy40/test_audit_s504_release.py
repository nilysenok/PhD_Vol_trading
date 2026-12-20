"""Exercise the independent release checks with the three artificial inputs only."""
import pytest

from audit_s504_release import adjustment, artificial, contrasts
from test_audit_s504_totals import example


def sample(*names):
    return {k:example('matrix',k) for k in names}


def test_preflight_s504_release():
    artificial()


def test_exclusions_are_not_interchangeable():
    tables = sample('support','exclusions','stage')
    results = contrasts(tables)
    assert results['omit']==dict(supported=1526,missing=0,unstable=740,exact_zero=1516)
    rows = tables['exclusions']
    rows[0] = rows[1]
    with pytest.raises(ValueError,match='duplicate'):
        contrasts(tables)


def test_lost_date_changes_support():
    tables = sample('support','exclusions','stage')
    tables['support'][0]['yes_matched_dates'] = 19
    with pytest.raises(ValueError,match='threshold'):
        contrasts(tables)


def test_no_reported_positive_from_disagreement():
    tables = sample('support','exclusions','stage')
    row = next(r for r in tables['stage'] if r['agreement'] is False)
    assert row['required']!='POSITIVE'
    row['required']='POSITIVE'
    with pytest.raises(ValueError,match='stage'):
        contrasts(tables)


def test_search_guard_uses_actual_count():
    tables = sample('maxT','search')
    for r in tables['maxT']:
        r.update(attempts=20796,guard=1.)
    for r in tables['search']:
        r.update(N=20796,search=1.,binary=19)
    adjustment(tables,20796)
    with pytest.raises(ValueError,match='search count'):
        adjustment(tables,20744)
    tables['search'][0]['holm'] = 0
    with pytest.raises(ValueError,match='probabilities'):
        adjustment(tables,20796)

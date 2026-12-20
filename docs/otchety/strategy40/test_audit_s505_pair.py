from copy import deepcopy

import pytest

from audit_s505_pair import PINS, artificial, metrics


def test_s505_comparison_integrity():
    for label in PINS:
        good = artificial(label)
        assert metrics(good)['books']==25
        for reason,edit in [('REF',lambda r:r['ref'].update(max_abs_table_delta=1e-14)),
                            ('pins',lambda r:r['roles']['independent'].pop('positions')),
                            ('removals',lambda r:r['books']['C'].update(removed=35)),
                            ('resized REF',lambda r:r['execution'].update(buys=118)),
                            ('book names',lambda r:r['books'].pop('E_CH'))]:
            corrupted = deepcopy(good)
            edit(corrupted)
            with pytest.raises(ValueError,match=reason):
                metrics(corrupted)


def test_combined_evening_count():
    data = artificial('matrix')
    data['books']['E_N']['trades'] -= 1
    data['books']['E_N']['removed'] = round(data['books']['E_N']['trades']*.05)
    with pytest.raises(ValueError,match='combined purchases'):
        metrics(data)


@pytest.mark.parametrize('name', ['M','L','C'])
def test_s505_partition(name):
    data = artificial('matrix')
    for prefix in ('','E_'):
        book = data['books'][prefix+name]
        book['trades'] += 500
        book['removed'] = round(book['trades']*.05)
    with pytest.raises(ValueError,match='conditional repeat|state partition'):
        metrics(data)

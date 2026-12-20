from copy import deepcopy

import pytest

from audit_s504_pair import PINS, artificial, metrics


def test_s504_comparison_integrity():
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
    # A missing trade still rounds to the same number of 5% removals.
    data['books']['E_Q']['trades'] -= 1
    with pytest.raises(ValueError,match='combined purchases'):
        metrics(data)

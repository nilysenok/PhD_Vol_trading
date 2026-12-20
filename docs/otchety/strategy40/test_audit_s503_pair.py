from copy import deepcopy

import pytest

from audit_s503_pair import PINS, artificial, metrics


def test_s503_comparison_integrity():
    for label in PINS:
        good = artificial(label)
        assert metrics(good)['books']==23
        for reason,edit in [('REF',lambda r:r['ref'].update(max_abs_table_delta=1e-14)),
                            ('pins',lambda r:r['roles']['independent'].pop('positions')),
                            ('removals',lambda r:r['books']['CP'].update(removed=35)),
                            ('resized REF',lambda r:r['execution'].update(buys=118)),
                            ('book names',lambda r:r['books'].pop('E_CR'))]:
            corrupted = deepcopy(good)
            edit(corrupted)
            with pytest.raises(ValueError,match=reason):
                metrics(corrupted)

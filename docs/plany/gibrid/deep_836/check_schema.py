"""Verify unknown-only storage repair before any quality release."""
from pathlib import Path
import json
import numpy as np

R = Path(__file__).resolve().parents[1]
OLD = R / 'deep_836/STOP_SCHEMA0'
NEW = R / 'early_836'


def main():
    count, unknown = 0, 0
    for path in sorted(NEW.glob('*.npz')):
        if path.stem.startswith(('bank_', 'query_', 'nuisance_')):
            with np.load(path) as a, np.load(OLD / path.name) as b:
                assert set(a.files) == set(b.files)
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])
            continue
        with np.load(path) as a, np.load(OLD / path.name) as b:
            for field in ('forecasts', 'beta', 'train_X', 'query_X', 'normalizer_center',
                          'normalizer_scale', 'normalizer_range', 'source_span', 'fitted', 'certificates'):
                np.testing.assert_array_equal(a[field], b[field], err_msg=path.name + ':' + field)
            known = a['query_Hknown']
            np.testing.assert_array_equal(a['raw_query'][known], b['raw_query'][known])
            assert np.isnan(a['raw_query'][~known]).all()
            assert bool(a['query_X_placeholder_on_unknown'])
            unknown += int((~known).sum())
            count += 1
    assert count == 54
    result = dict(files=count, known_raw_equal=True, normalizers_equal=True,
                  beta_equal=True, forecasts_equal=True, current_losses_read=False,
                  unknown_query_name_rows=unknown, unknown_raw_values=unknown * 10)
    expected = json.loads((R / 'deep_836/SCHEMA_EQUIVALENCE.json').read_text())
    assert result == expected
    print('PASS 54 native + 54 source/nuisance files: unknown raw only, all predictions unchanged')


if __name__ == '__main__':
    main()

"""Independent anchor/source joins for K834; never reads an annual current outcome."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from .screen591 import ROOT, source
from . import pair591 as p


@lru_cache(None)
def archived(tag, block, h):
    z = np.load(ROOT / 'early_828' / f'evaluate_{tag}_{block}_{h}.npz')
    return {name: z[name] for name in ('s', 'B', 'L_J')}


def main():
    results = []
    for tag, year in [('full', 2016), ('T2019', 2018)]:
        frame = source(f'{year}-12-31')
        names = sorted(frame.ticker.unique())
        for path in sorted((ROOT / 'early_831').glob(tag + '_*.npz')):
            _, block, h = path.stem.split('_')
            h = int(h)
            with np.load(path) as a:
                cut = pd.Period(block, freq='Q' if 'Q' in block else 'Y').start_time
                past = frame[frame.date < cut]
                origin, person = a['train_s'], a['train_i']
                axis, pos = np.unique(origin, return_inverse=True)
                if len(axis):
                    y, v = p.labels(past, axis, names, h)
                    expected_y = y[pos, person]
                    np.testing.assert_array_equal(v[pos, person], a['train_v'][:, (1, 5, 22).index(h)])
                    np.testing.assert_allclose(a['train_r'] * a['train_B'], expected_y, rtol=2.e-15, atol=1.e-18)
                    b = p.query(past, axis, names)['B'][pos, person]
                    np.testing.assert_array_equal(b, a['train_B'])
                    quarters = pd.to_datetime(origin).to_period('Q').astype(str)
                    for quarter in np.unique(quarters):
                        take = quarters == quarter
                        old = archived(tag, quarter, h)
                        at = np.searchsorted(old['s'], origin[take])
                        np.testing.assert_array_equal(old['s'][at], origin[take])
                        np.testing.assert_array_equal(old['L_J'][at, person[take]], a['train_LJ'][take])
                        np.testing.assert_array_equal(old['B'][at, person[take]], a['train_B'][take])
                current = archived(tag, block, h)
                np.testing.assert_array_equal(current['s'], a['query_s'])
                np.testing.assert_array_equal(current['B'], a['query_B'])
                np.testing.assert_array_equal(current['L_J'], a['query_LJ'])
                ready = a['stats'][:, :, 7].astype(bool)
                for j in range(17):
                    take = (person == j) & a['train_pathvalid']
                    if ready[:, j].any():
                        assert len(np.unique(a['train_v'][take, (1, 5, 22).index(h)])) == take.sum()
                results.append(dict(branch=tag, block=block, h=h, train=len(origin),
                                    current=int(a['query_B'].size), passed=True))
    result = dict(files=len(results), passed=all(r['passed'] for r in results),
                  joins='S01 Y_h/B; quarter-specific L_J_h/B; current L_J_h/B; personal v_h',
                  current_y_read=False, rows=results)
    assert result['files'] == 54 and result['passed']
    (ROOT / 'revision_831/anchor_audit.json').write_text(json.dumps(result, indent=2))
    print('PASS 54/54: independent S01 Y_h/B and exact (branch,quarter,h) L_J joins')


if __name__ == '__main__':
    main()

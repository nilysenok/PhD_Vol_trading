"""K838 direct source audit of native target/anchor for every horizon."""
import json
import numpy as np
import pandas as pd
from .screen591 import ROOT, source
from .audit831 import archived
from . import pair591 as p


def main():
    rows = []
    for tag, year in [('full', 2016), ('T2019', 2018)]:
        frame = source(f'{year}-12-31')
        names = sorted(frame.ticker.unique())
        for path in sorted((ROOT / 'early_835').glob(tag + '_*.npz')):
            _, block, h = path.stem.split('_')
            h = int(h)
            with np.load(path) as a:
                assert a['target_anchor'].item() == f'L_J_h{h}'
                cut = pd.Period(block, freq='Q' if 'Q' in block else 'Y').start_time
                past = frame[frame.date < cut]
                s, i = a['train_s'], a['train_i']
                axis, pos = np.unique(s, return_inverse=True)
                if len(axis):
                    y, v = p.labels(past, axis, names, h)
                    np.testing.assert_array_equal(v[pos, i], a['train_v'][:, (1, 5, 22).index(h)])
                    np.testing.assert_allclose(a['train_r'] * a['train_LJ'], y[pos, i], atol=1.e-18, rtol=2.e-15)
                    quarters = pd.to_datetime(s).to_period('Q').astype(str)
                    for quarter in np.unique(quarters):
                        take = quarters == quarter
                        old = archived(tag, quarter, h)
                        at = np.searchsorted(old['s'], s[take])
                        np.testing.assert_array_equal(old['s'][at], s[take])
                        np.testing.assert_array_equal(old['L_J'][at, i[take]], a['train_LJ'][take])
                current = archived(tag, block, h)
                np.testing.assert_array_equal(current['L_J'], a['query_LJ'])
                np.testing.assert_array_equal(current['s'], a['query_s'])
                rows.append(dict(branch=tag, block=block, h=h, passed=True, train=len(s)))
    assert len(rows) == 54 and all(row['passed'] for row in rows)
    result = dict(files=54, passed=True, current_y_read=False, rows=rows)
    (ROOT / 'deep_835/anchor_audit.json').write_text(json.dumps(result, indent=2))
    print('PASS 54/54: Y_h/L_J_h from physical past and exact quarter/source joins')


if __name__ == '__main__':
    main()

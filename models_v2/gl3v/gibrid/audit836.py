"""K839 exact source/horizon and historical own-cut H joins, without current y."""
import json
from functools import lru_cache
import numpy as np
import pandas as pd
from .screen591 import ROOT, source
from . import pair591 as p

DIR = ROOT / 'early_836'


@lru_cache(None)
def snapshot(tag, block):
    with np.load(DIR / f'nuisance_{tag}_{block}.npz') as a, np.load(DIR / f'query_{tag}_{block}.npz') as q:
        return {key: a[key].copy() for key in ('s', 'H', 'stats', 'bank_cut', 'bank_hash')}, {
            key: q[key].copy() for key in ('q', 'c', 'source_capture_local_date')}


def main():
    rows = []
    panels = {tag: source(f'{year}-12-31') for tag, year in [('full', 2016), ('T2019', 2018)]}
    for path in sorted(DIR.glob('*.npz')):
        if path.stem.startswith(('bank_', 'query_', 'nuisance_')):
            continue
        tag, block, h = path.stem.split('_')
        h = int(h)
        z = (1, 5, 22).index(h)
        cut = pd.Period(block, freq='Q' if 'Q' in block else 'Y').start_time
        with np.load(path) as a:
            names = list(a['names'])
            s, i = a['train_s'], a['train_i']
            assert (a['train_v'][:, 2] < np.datetime64(cut, 'D')).all()
            assert (a['historical_bank_cut'] <= s).all()
            axis, at = np.unique(s, return_inverse=True)
            if len(axis):
                frame = panels[tag][panels[tag].date < cut]
                y, v = p.labels(frame, axis, names, h)
                np.testing.assert_array_equal(v[at, i], a['train_v'][:, z])
                np.testing.assert_allclose(y[at, i], a['train_Y'], rtol=2.e-15, atol=1.e-18)
                np.testing.assert_allclose(y[at, i] / a['train_parent_LJ'], a['train_rho'], rtol=2.e-15, atol=1.e-15)
                quarters = pd.to_datetime(s).to_period('Q').astype(str)
                for quarter in np.unique(quarters):
                    take = quarters == quarter
                    old, q = snapshot(tag, quarter)
                    pos = np.searchsorted(old['s'], s[take])
                    np.testing.assert_array_equal(old['s'][pos], s[take])
                    assert old['stats'][pos, i[take], 12].all()
                    np.testing.assert_array_equal(old['H'][:, pos, i[take], z], a['historical_H'][:, take])
                    np.testing.assert_array_equal(q['q'][pos], a['historical_q'][take])
                    np.testing.assert_array_equal(q['c'][pos], a['historical_c'][take])
                    np.testing.assert_array_equal(a['historical_bank_cut'][take],
                                                 np.full(int(take.sum()), old['bank_cut']))
                    assert (a['historical_bank_hash'][take] == old['bank_hash'].item()).all()
                    assert (q['source_capture_local_date'][pos] < s[take]).all()
            known = a['query_Hknown']
            assert np.isnan(a['raw_query'][~known]).all()
            assert np.isfinite(a['raw_query'][known]).all()
            assert np.isfinite(a['raw_train']).all()
            for k, columns in enumerate(a['active_columns']):
                assert (a['beta'][k, :, ~columns] == 0).all()
                for j in range(17):
                    if not a['fitted'][k, j]:
                        assert np.isnan(a['certificates'][k, j]).all()
                        assert (a['forecasts'][k, :, j] == a['query_parent_LJ'][:, j]).all()
            rows.append(dict(branch=tag, block=block, h=h, paired=len(s), passed=True))
    assert len(rows) == 54
    out = dict(files=54, passed=True, current_y_read=False,
               checks='physical native Y_h/LJ_h; historical own-cut H; capture as-of; unknown raw; cold flags', rows=rows)
    (ROOT / 'deep_836/anchor_provenance.json').write_text(json.dumps(out, indent=2))
    print('PASS 54/54: source/horizon/own-cut H/capture chronology and honest unknown/cold flags')


if __name__ == '__main__':
    main()

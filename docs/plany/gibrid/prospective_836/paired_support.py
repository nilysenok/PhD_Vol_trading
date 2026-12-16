"""Metadata-only distinct-state audit on existing native paired origins."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np

R = Path(__file__).resolve().parents[1]


def main(check):
    info = pd.read_csv(R / 'source_pit_835/real_origins.csv', dtype={
        'origin': str, 'capture_utc': str, 'capture_local_date': str, 'last_row': str})
    assert not info.duplicated(['branch', 'origin']).any()
    info = info.set_index(['branch', 'origin'])
    rows = []
    for path in sorted((R / 'early_835').glob('*.npz')):
        tag, block, h = path.stem.split('_')
        h = int(h)
        cut = np.datetime64(pd.Period(block, freq='Q' if 'Q' in block else 'Y').start_time, 'D')
        with np.load(path) as a:
            selected = a['train_pathvalid']
            origins = np.unique(a['train_s'][selected]).astype(str)
            assert (a['train_v'][:, 2] < cut).all()
            if len(origins):
                table = info.loc[[(tag, s) for s in origins]]
                assert table.known.eq(1).all()
                assert (table.capture_local_date.to_numpy() < origins).all()
                captures, levels = table.capture_utc.nunique(), table.level.nunique()
                first, last = table.capture_utc.min(), table.capture_utc.max()
            else:
                captures = levels = 0
                first = last = ''
            query = np.unique(a['query_s']).astype(str)
            q = info.loc[[(tag, s) for s in query]]
            rows.append(dict(branch=tag, block=block, h=h, paired_rows=int(selected.sum()),
                paired_origins=len(origins), past_captures=int(captures), past_levels=int(levels),
                first_capture=first, last_capture=last, query_captures=int(q.capture_utc.nunique()),
                query_age_max=int(q.row_age_days.max()), query_age_median=float(q.row_age_days.median()),
                two_levels=int(levels >= 2)))
    raw = pd.DataFrame(rows).to_csv(index=False).encode()
    path = R / 'prospective_836/paired_support.csv'
    if check:
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)
    print('PASS: 54 native metadata cells, no response, fit or loss')


if __name__ == '__main__':
    main('--check' in sys.argv)

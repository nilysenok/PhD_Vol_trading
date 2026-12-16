"""K838 quality release, guarded by native-anchor and independent support audits."""
import json
import sys
from hashlib import sha256
import numpy as np
import pandas as pd
from .screen591 import ROOT, source, evaluate, metrics
from .evaluate831 import decisions, REFS
from . import pair591 as p

DIR = ROOT / 'early_835'
OUT = ROOT / 'deep_835'


def run(check):
    review = json.loads((ROOT / 'review_835/validation.json').read_text())
    assert review['passed'] and review['files'] == 54, 'independent 54-file audit required'
    anchor = json.loads((OUT / 'anchor_audit.json').read_text())
    assert anchor['passed'] and anchor['files'] == 54, 'source and horizon audit required'
    gates = pd.read_csv(DIR / 'gate.csv')
    assert len(gates) == 6 and gates.passed.eq(1).all(), 'support must pass before reading current y'
    support = pd.read_csv(DIR / 'support.csv', dtype={'block': str})
    tables, days = dict(ledger=[], groups=[]), []
    panels = {tag: source(f'{year}-12-31') for tag, year in [('full', 2016), ('T2019', 2018)]}
    for path in sorted(DIR.glob('*.npz')):
        tag, block, h = path.stem.split('_')
        h = int(h)
        key = dict(branch=tag, block=block, h=h)
        with np.load(path) as a, np.load(ROOT / 'early_828' / f'evaluate_{tag}_{block}_{h}.npz') as old:
            assert a['target_anchor'].item() == f'L_J_h{h}'
            np.testing.assert_array_equal(a['query_s'], old['s'])
            np.testing.assert_array_equal(a['names'], old['names'])
            np.testing.assert_array_equal(a['query_LJ'], old['L_J'])
            forecasts = {name: old[name] for name in ['B', 'XP', 'T0', 'C_J', 'L_J', 'D', 'R']}
            forecasts.update(dict(zip('CFSM', a['forecasts'])))
            hashes = {name: sha256(np.ascontiguousarray(value, dtype='<f8').tobytes()).hexdigest()
                      for name, value in forecasts.items()}
            t = p.query(panels[tag], old['s'], list(old['names']))['t']
            local = dict(ledger=[], groups=[])
            annual = 'Q' not in block
            evaluate(old['names'], old['s'], annual, old['y'], forecasts, t, hashes, local)
            for name in local:
                tables[name].extend(dict(**key, **row) for row in local[name])
            if annual:
                y = old['y']
                scale = 17 * (y > 0).sum(0)
                candidate = metrics(y, forecasts['F'])[0]
                for name in REFS:
                    gain = ((metrics(y, forecasts[name])[0] - candidate) / scale).sum(1)
                    days.extend(dict(**key, control=name, date=str(d), gain=float(v))
                                for d, v in zip(old['s'], gain))
        print(tag, block, h, flush=True)
    frames = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    frames['days'] = pd.DataFrame(days)
    frames['decision'] = decisions(frames['ledger'], frames['groups'], support)
    assert len(frames['ledger']) == 594
    for name, frame in frames.items():
        contents = frame.to_csv(index=False).encode()
        path = OUT / (name + '.csv')
        if check:
            assert path.read_bytes() == contents, path
        else:
            with path.open('xb') as stream:
                stream.write(contents)
    print('ADMISSION', int(frames['decision'].passed.sum()), '/6')


if __name__ == '__main__':
    if '--release' not in sys.argv:
        raise SystemExit('use --release [--check]; all support guards are mandatory')
    run('--check' in sys.argv)

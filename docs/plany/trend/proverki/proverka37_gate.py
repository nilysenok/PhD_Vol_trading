"""Independent S4 verification of ALREADY OPENED pair121; run only on conductor signal.

python3 docs/plany/trend/proverki/proverka37_gate.py --opened121 /tmp/trend37_gate.json
No writes to registry, passes or openings. Importing this module reads no market data.
Shared independent core: proverka37.calculate; shared production data loader only.
"""
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'scripts' / 'trend'))
from proverka37 import calculate, NAME
import cel_dannye as D
import cel_dannye3 as D3
import cel_run9 as R9

START = np.datetime64('2022-01-03')
LAST = np.datetime64('2026-02-03')
HARD = np.datetime64('2026-02-27')
CEL = ROOT / 'docs' / 'plany' / 'trend' / 'cel'


def load_opened121():
    # Refuse to access selection data before the actual numbered opening exists.
    with (CEL / 'vorota.csv').open(newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if int(r['num']) == 121]
    assert len(rows) == 1 and rows[0]['s4'] == NAME, 'Opening121 not recorded for candidate37'
    path = CEL / 'vorota' / '121' / (NAME + '.parquet')
    assert path.is_file(), 'Opening121 saved series missing'
    # Explicit bounded read, including the saved reference. Never use unfiltered load_series.
    q = pd.read_parquet(path, filters=[('date', '>=', pd.Timestamp(START)),
                                        ('date', '<', pd.Timestamp(LAST + 1))])
    assert len(q) and np.datetime64(q.date.max(), 'D') <= LAST <= HARD
    assert pd.Timestamp(D.LAST['vorota']) == pd.Timestamp(LAST)
    with D.gate():
        assert np.datetime64(D.last_day('vorota'), 'D') == LAST
        # All source readers filter at read time, development warm-up retained.
        raw = D3.load_market3('vorota')
        mk = R9.Bundle(raw, 'vorota').market('dv')
    for tf in mk.bars.values():
        for b in tf.values():
            assert b.day.max() <= LAST
    assert mk.ref['idx'][0].max() <= LAST
    assert np.datetime64(mk.rate.index.max(), 'D') <= LAST
    return mk, q


def compare_saved(result, q):
    dates, P, G, C, positions = result
    assert dates.max() <= LAST and LAST <= HARD
    errors = {}
    for j, t in enumerate(D.TICKERS):
        z = q[q.ticker == t]
        ix = np.searchsorted(dates, z.date.values.astype('datetime64[D]'))
        assert np.array_equal(dates[ix], z.date.values.astype('datetime64[D]'))
        for key, a, col in [('P', P, 'pos'), ('G', G, 'g_close'), ('C', C, 'cost')]:
            errors[key] = max(errors.get(key, 0.), float(np.max(abs(a[ix, j] - z[col].values))))
    return errors


def perturb(mk, cutoff):
    bad = copy.deepcopy(mk)
    for tf in bad.bars.values():
        for b in tf.values():
            for field in ('c', 'o', 'h', 'l'):
                getattr(b, field)[b.day > cutoff] *= 1.5
            if b.div is not None:
                b.div[b.day > cutoff] *= 2
    dates, close = bad.ref['idx']
    close[dates > cutoff] *= 1.5
    return bad


def main(output):
    mk, q = load_opened121()
    result = calculate(mk)
    evidence = {'opening': 121, 'candidate': NAME, 'last': str(LAST),
                'max_diff': compare_saved(result, q), 'future_perturb': {}}
    for text in ('2023-06-01', '2024-06-03'):
        cutoff = np.datetime64(text)
        got = calculate(perturb(mk, cutoff))
        use = (result[0] >= START) & (result[0] <= cutoff)
        evidence['future_perturb'][text] = {
            key: float(np.max(abs(result[k][use] - got[k][use])))
            for k, key in enumerate(('P', 'G', 'C'), 1)}
    evidence['leverage_max'] = float(np.max(abs(result[4]).sum(axis=1))/17)
    assert max(evidence['max_diff'].values()) < 1e-12, evidence
    assert all(max(v.values()) < 1e-12 for v in evidence['future_perturb'].values()), evidence
    assert evidence['leverage_max'] <= 1 + 1e-9
    Path(output).write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(evidence, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--opened121':
        raise SystemExit('Requires conductor signal after opening121: --opened121 /tmp/result.json')
    main(sys.argv[2])

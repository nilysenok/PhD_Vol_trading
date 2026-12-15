"""Compare available S certificate metadata; mark opaque hashes pending."""
from pathlib import Path
from fractions import Fraction as F
import gzip
import json
import re
import contracts

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
VERSIONS = dict(E2016='own_S_E2016_04', E2018='own_S_E2018_03')


def rows(path):
    if not path.exists():
        return []
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream]


def bound(text):
    assert text.startswith('[') and text.endswith(']')
    a, b = [F(x.strip()) for x in text[1:-1].split(',')]
    assert 0 <= a <= b <= F(1, 10**12)


totals = dict(parameters=0, equation_rows=0, residuals=0, ready_dates=0, cold_dates=0)
details = []
for block in contracts.blocks():
    branch, name, cut = [block[k] for k in ['branch', 'block', 'cut']]
    author = BASE / 'reserve/r22/history/optimized' / VERSIONS[branch]
    own = HERE / 'historical_S_run1' / branch
    suffix = f'_{branch}_{name}.jsonl.gz'
    ap = {r['ticker']: r for r in rows(author / ('parameters' + suffix))}
    op = {r['ticker']: r for r in rows(own / ('parameters' + suffix))}
    assert len(ap) == len(op) == 17 and set(ap) == set(op)
    for ticker, x in ap.items():
        y = op[ticker]['coarse']
        assert x['cut'] == op[ticker]['cut'] == cut
        assert x['training_rows'] == y['n'] and x['distinct'] == y['distinct_targets']
        assert x['ready'] == (not y['cold'])
        if x['ready']:
            assert re.fullmatch('[0-9a-f]{64}', x['coefficient_sha256'])
            cert = x['equation_certificate']
            assert cert['digits'] in [96, 192, 384, 768]
            for value in cert['residuals']:
                bound(value)
            totals['equation_rows'] += len(cert['residuals'])
        totals['parameters'] += 1
    ag = rows(author / ('geometry' + suffix))
    ai = rows(author / ('issuance' + suffix))
    ready = {r['s']: r['ready_D'] for r in ai}
    assert len(ag) == len(ready)
    assert {r['s'] for r in ag} == set(ready)
    for r in ag:
        if not ready[r['s']]:
            assert r['reason'] == 'public_not_ready' and r['cosine'] is None
            assert r['zero_D'] == r['zero_U'] == 17
            totals['cold_dates'] += 1
        else:
            for key in ['norm_D_squared', 'norm_U_squared', 'cosine']:
                assert r[key] is not None
            assert 0 <= r['sign_flips'] <= 17 and 0 <= r['unresolved_signs'] <= 17
            totals['ready_dates'] += 1
    ar = rows(author / ('residuals' + suffix))
    og = rows(own / ('geometry' + suffix))
    ak = {(r['s'], r['rule']): r for r in ar}
    ok = {(r['s'], r['policy']): r for r in og}
    assert len(ak) == len(ar) and len(ok) == len(og) and set(ak) == set(ok)
    for key, x in ak.items():
        y = ok[key]
        assert x['rank'] == y['rank'] and x['digits'] == y['precision']
        assert 0 <= x['rank'] <= 5 and x['digits'] in [96, 192, 384, 768]
        assert re.fullmatch('[0-9a-f]{64}', x['certificate_sha256'])
        assert re.fullmatch('[0-9a-f]{64}', x['score_sha256'])
    totals['residuals'] += len(ar)
    details.append(dict(branch=branch, block=name, residuals=len(ar), parameters=len(ap)))
print(json.dumps(dict(status='PASS_AVAILABLE_METADATA_ONLY', totals=totals, blocks=details,
                     pending=['cross-program numeric coefficients and scores',
                              'ideal geometry and certificate contents behind author hashes'],
                     E_openings=0), indent=2))

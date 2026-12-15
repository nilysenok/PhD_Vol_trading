"""Prove the two 2015Q1 empty residual streams, without evaluation E."""
from pathlib import Path
import gzip
import hashlib
import json

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]


def rows(path):
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream]


results = []
for branch, version, digest in [
    ('E2016', 'own_S_E2016_04', '3d33e0db1e58d9bb37c65a4506076160ca993449d9bc1c3819912e075f1d81ee'),
    ('E2018', 'own_S_E2018_03', 'a8cf30eb7609236756ac6ee02320c8c5f26f79b2cbb405cbc4e11aec0b76015b')]:
    author = BASE / 'reserve/r22/history/optimized' / version
    own = HERE / 'historical_S_run1' / branch
    frozen = author / 'OWN_FINAL_FREEZE.json'
    assert hashlib.sha256(frozen.read_bytes()).hexdigest() == digest
    seal = json.loads(frozen.read_text())
    for name, value in seal['files'].items():
        assert hashlib.sha256((author / name).read_bytes()).hexdigest() == value
    suffix = f'_{branch}_2015Q1.jsonl.gz'
    ap = rows(author / ('parameters' + suffix))
    op = rows(own / ('parameters' + suffix))
    assert len(ap) == len(op) == 17
    assert {r['ticker'] for r in ap} == {r['ticker'] for r in op}
    assert all(r['cut'] == '2015-01-01' and not r['ready']
               and r['training_rows'] == r['distinct'] == 0
               and r['last_tp'] is None for r in ap)
    assert all(r['cut'] == '2015-01-01' and r['coarse']['cold']
               and r['coarse']['n'] == r['coarse']['distinct_targets'] == 0
               and r['loadings']['n'] == 0 for r in op)
    for side in [author, own]:
        issue = rows(side / ('issuance' + suffix))
        assert len(issue) == 1530 and len({r['s'] for r in issue}) == 90
        assert all(not r['ready_D'] and not r['ready_U'] and not r['ready_S'] for r in issue)
        for r in issue:
            assert r['pi']['B'] == (0.).hex() and r['pi']['X'] == (1.).hex()
            assert all(value == (.5).hex() for rule, value in r['pi'].items()
                       if rule not in ['B', 'X'])
    assert not (author / ('residuals' + suffix)).exists()
    assert rows(own / ('residuals' + suffix)) == []
    assert rows(own / ('geometry' + suffix)) == []
    ag = rows(author / ('geometry' + suffix))
    assert len(ag) == 90
    assert all(r['reason'] == 'public_not_ready' and r['cosine'] is None
               and r['zero_D'] == r['zero_U'] == 17 for r in ag)
    results.append({'branch': branch, 'block': '2015Q1', 'calendar_days': 90,
                    'issuance': 1530, 'frozen_training_rows': 0,
                    'ready_dates': 0, 'required_residual_rows': 0})
print(json.dumps({'status': 'PASS_EMPTY_RESIDUAL_PROOF', 'blocks': results,
                  'E_openings': 0}, indent=2))

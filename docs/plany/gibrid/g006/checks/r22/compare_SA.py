"""Independent S-A interface audit. No source history or evaluation E."""
from pathlib import Path
from datetime import date, timedelta
import gzip
import hashlib
import json
import sys
import contracts

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
VERSIONS = {
    'E2016': ('own_S_E2016_04', '3d33e0db1e58d9bb37c65a4506076160ca993449d9bc1c3819912e075f1d81ee'),
    'E2018': ('own_S_E2018_03', 'a8cf30eb7609236756ac6ee02320c8c5f26f79b2cbb405cbc4e11aec0b76015b')}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path):
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream]


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def project(row, side, cut, source_sha):
    s = date.fromisoformat(row['s'])
    previous = (s - timedelta(days=1)).isoformat()
    assert row['source_cut'] == (previous if side == 'author' else cut), 'raw_source_cut'
    assert cut <= row['s']
    result = dict(row, raw_source_cut=row['source_cut'], implementation=side,
                  original_stream_sha256=source_sha, source_cut=previous, fit_cut=cut)
    assert result['source_cut'] < result['s'] and result['fit_cut'] <= result['s']
    return result


def synthetic():
    row = dict(s='2015-04-04', source_cut='2015-04-03')
    assert project(row, 'author', '2015-04-01', 'fake')['fit_cut'] == '2015-04-01'
    assert project(dict(row, source_cut='2015-04-01'), 'independent', '2015-04-01', 'fake')['source_cut'] == '2015-04-03'
    for side, bad in [('author', '2015-03-31'), ('author', '2015-04-04'),
                      ('independent', '2015-04-03'), ('independent', '2015-03-31')]:
        try:
            project(dict(row, source_cut=bad), side, '2015-04-01', 'fake')
        except AssertionError:
            pass
        else:
            raise AssertionError('mutated boundary accepted')
    assert project(dict(s='2015-04-01', source_cut='2015-03-31'), 'author', '2015-04-01', 'fake')['source_cut'] == '2015-03-31'
    print('PASS_SYNTHETIC_S_A: both dates, weekend, cut, four corruptions')


def write_projection(path, values):
    with path.open('xb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as stream:
            for value in values:
                stream.write(canonical(value) + b'\n')
    return sha(path)


def run(output):
    assert HERE in output.parents and not output.exists()
    output.mkdir()
    own_root = HERE / 'historical_S_run1'
    own_freeze = own_root / 'FROZEN_OWN.json'
    assert sha(own_freeze) == '65a96f42241b409b31851440500dda90e9c8398483043dc01e67319539bc6b60'
    for name, digest in json.loads(own_freeze.read_text())['files'].items():
        assert sha(own_root / name) == digest, name
    verified = {}
    for branch, (version, digest) in VERSIONS.items():
        root = BASE / 'reserve/r22/history/optimized' / version
        assert sha(root / 'OWN_FINAL_FREEZE.json') == digest
        seal = json.loads((root / 'OWN_FINAL_FREEZE.json').read_text())
        for name, value in seal['files'].items():
            assert sha(root / name) == value, name
        verified[branch] = root
    differences, projections, totals = {}, [], {'issuance': 0, 'labels': 0}

    def compare(x, y, field, key):
        if x != y:
            item = differences.setdefault(field, {'count': 0, 'examples': []})
            item['count'] += 1
            if len(item['examples']) < 3:
                item['examples'].append(dict(key=key, author=x, independent=y))

    for block in contracts.blocks():
        branch, name, cut, stop = [block[k] for k in ['branch', 'block', 'cut', 'stop']]
        author, own = verified[branch], own_root / branch
        suffix = f'_{branch}_{name}.jsonl.gz'
        ap, op = records(author / ('parameters' + suffix)), records(own / ('parameters' + suffix))
        assert all(p['cut'] == cut and p['stop'] == stop and (p['last_tp'] is None or p['last_tp'] < cut) for p in ap)
        assert all(p['cut'] == cut for p in op)
        boundaries = json.loads((own / 'MANIFEST.json').read_text())['block_boundaries'][name]
        assert boundaries == dict(cut=cut, stop=stop)
        aseal = json.loads((author / 'block_seal.json').read_text())
        ab = next(p for p in aseal['blocks'] if p['block'] == name)
        assert ab['cut'] == cut and ab['stop'] == stop
        assert ab['source_cut'] == (date.fromisoformat(stop)-timedelta(days=1)).isoformat()
        assert ab['partial_fixture'] is False
        streams = {}
        for side, root in [('author', author), ('independent', own)]:
            path = root / ('issuance' + suffix)
            source_digest = sha(path)
            values = [project(r, side, cut, source_digest) for r in records(path)]
            assert all(cut <= r['s'] < stop for r in values)
            target = output / (side + '_issuance' + suffix)
            projections.append(dict(path=target.name, sha256=write_projection(target, values),
                                    original_sha256=sha(path), rows=len(values)))
            streams[side] = values
        aa, oo = streams['author'], streams['independent']
        keyfields = ['branch', 'block', 's', 'ticker']
        keys = lambda rr: [tuple(r[k] for k in keyfields) for r in rr]
        assert keys(aa) == keys(oo) and len(set(keys(aa))) == len(aa)
        for x, y in zip(aa, oo):
            key = {k: x[k] for k in keyfields}
            for field in ['u','target_idx','source_cut','fit_cut','B','X','mu_old','ready_D','ready_U','ready_S','pi']:
                compare(x[field], y[field], 'issuance.' + field, key)
        totals['issuance'] += len(aa)
        aa, oo = records(author / ('labels' + suffix)), records(own / ('labels' + suffix))
        aa, oo = sorted(aa, key=lambda x: tuple(x[k] for k in keyfields)), sorted(oo, key=lambda x: tuple(x[k] for k in keyfields))
        assert keys(aa) == keys(oo) and len(set(keys(aa))) == len(aa)
        for x, y in zip(aa, oo):
            key = {k: x[k] for k in keyfields}
            for field in ['target_idx','v','received','Y','R','P']:
                compare(x[field], y[field], 'labels.' + field, key)
            compare(x['status'], y['reason'], 'labels.status', key)
        totals['labels'] += len(aa)
    assert totals == dict(issuance=37264, labels=37264)
    result = dict(status='FAIL_S_A' if differences else 'PASS_S_A_SHARED_FIELDS',
                  differences=differences, counts=totals, projections=projections,
                  E_openings=0, technical_comparison_passes=1,
                  original_S_FORMAT_status='FAIL_PRESERVED_SOURCE_CUT')
    (output / 'RESULT.json').write_text(json.dumps(result, indent=2))
    print(result['status'], totals, 'difference fields', len(differences))


if __name__ == '__main__':
    synthetic()
    if len(sys.argv) > 1:
        try:
            run(Path(sys.argv[1]).resolve())
        except BaseException:
            import traceback
            target = Path(sys.argv[1]) / 'STOP_INITIAL.txt'
            target.write_text(traceback.format_exc())
            raise

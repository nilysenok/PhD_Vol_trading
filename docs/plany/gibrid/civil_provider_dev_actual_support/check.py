"""Independent DEV issue-ledger support; no raw/oracle/quality reader."""
from datetime import date, datetime, time, timedelta, timezone
from hashlib import sha256
import argparse
import json
from math import isfinite
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

DOC = Path(__file__).resolve().parent
ROOT = DOC.parents[3]
PRIMARY = ROOT / 'docs/plany/gibrid/civil_provider_dev'
NAMES = ('AFLT', 'ALRS', 'HYDR', 'IRAO', 'LKOH', 'LSRG', 'MGNT', 'MOEX', 'MTLR',
         'MTSS', 'NVTK', 'OGKB', 'PHOR', 'RTKM', 'SBER', 'TATN', 'VTBR')
H = (1, 5, 22)
ZONE = ZoneInfo('Europe/Moscow')
FIELDS = {'request', 'issued_at', 'status', 'denominator_hex', 'feature_hash',
          'state_hash', 'source_hash', 'parameter_hash', 'ready'}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def digest_file(path):
    h = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def key(request):
    return request['branch'], request['origin'], request['name'], request['h']


def expected_issue_order(tag, endpoint):
    day = date(2015, 1, 1)
    while day <= date.fromisoformat(endpoint):
        for h in H:
            for name in NAMES:
                yield tag, day.isoformat(), name, h
        day += timedelta(days=1)


def parse_issue(raw, expected):
    row = json.loads(raw)
    assert set(row) == FIELDS and set(row['request']) == {'branch', 'origin', 'name', 'h'}
    assert raw == canonical(row) + b'\n' and key(row['request']) == expected
    assert row['status'] == 'OK' and type(row['ready']) is bool
    denominator = float.fromhex(row['denominator_hex'])
    assert isfinite(denominator) and denominator > 0
    stamp = datetime.fromisoformat(row['issued_at'])
    assert stamp.tzinfo is not None
    morning = datetime.combine(date.fromisoformat(expected[1]), time(9), ZONE)
    assert stamp.astimezone(timezone.utc) == morning.astimezone(timezone.utc)
    for field in ('feature_hash', 'state_hash', 'source_hash', 'parameter_hash'):
        value = row[field]
        assert len(value) == 64 and all(c in '0123456789abcdef' for c in value)
    return row


def array_digest(np, arrays):
    value = sha256()
    for label, item in sorted(arrays.items()):
        a = np.asarray(item)
        value.update(label.encode()); value.update(str(a.dtype).encode())
        value.update(str(a.shape).encode()); value.update(np.ascontiguousarray(a).tobytes())
    return value.hexdigest()


def complete_guard():
    sys.path.insert(0, str(PRIMARY))
    from guard import preflight, expected_keys
    permit = preflight()  # Explicit committed grant before output/numeric reader imports.
    data = PRIMARY / 'data'
    manifest_path = data / 'manifest.json'
    if not manifest_path.exists():
        raise ValueError('WAIT_COMPLETE_PRIMARY54; no payload read')
    manifest = json.loads(manifest_path.read_text())
    wanted = expected_keys()
    assert manifest['scope'] == 'CIVIL_OWN_LJ_DEV_PARITY_ONLY'
    assert manifest['availability_kind'] == 'SIMULATED_REPLAY_CONTRACT'
    assert manifest['historical_ingestion_evidence'] is False
    assert manifest['metrics_computed'] == manifest['final_panels_read'] == 0
    assert manifest['oracle_as_input'] is False and manifest['purpose_seal'] == permit.seal_sha256
    assert len(manifest['records']) == 54 and {r['key'] for r in manifest['records']} == wanted
    assert {p.stem for p in data.glob('*.npz')} == wanted
    assert all((data / (name + '_civil_issues.jsonl')).exists() for name in ('full', 'T2019'))
    assert {(b['branch'], b['endpoint']) for b in manifest['branches']} == {
        ('full', '2016-12-31'), ('T2019', '2018-12-31')}
    for record in manifest['records']:
        assert record['file'] == record['key'] + '.npz'
        assert digest_file(data / record['file']) == record['sha256']
    return data, manifest


def check():
    data, manifest = complete_guard()
    import numpy as np  # No numeric import/read before explicit grant + complete54.
    issues, ledgers = {}, {}
    counts = {}
    for tag, endpoint in (('full', '2016-12-31'), ('T2019', '2018-12-31')):
        summary = next(b for b in manifest['branches'] if b['branch'] == tag)
        path = data / (tag + '_civil_issues.jsonl')
        assert digest_file(path) == summary['append_log_sha256']
        sequence, seals, count, previous = iter(expected_issue_order(tag, endpoint)), {}, 0, None
        parameter_by_block = {}
        with path.open('rb') as stream:
            for raw in stream:
                expected = next(sequence, None)
                assert expected is not None
                row = parse_issue(raw, expected); k = key(row['request'])
                assert k not in issues
                issues[k] = row; seals[k] = sha256(raw[:-1]).hexdigest(); count += 1
                d = date.fromisoformat(k[1]); outer = int(endpoint[:4])
                block = str(outer) if d.year == outer else f'{d.year}Q{(d.month-1)//3+1}'
                parameter_by_block.setdefault(block, row['parameter_hash'])
                assert row['parameter_hash'] == parameter_by_block[block]
                if previous is not None and previous['request']['origin'] == k[1]:
                    for field in ('state_hash', 'source_hash', 'parameter_hash'):
                        assert row[field] == previous[field]
                    if previous['request']['h'] == k[3]:
                        assert row['feature_hash'] == previous['feature_hash']
                previous = row
        assert next(sequence, None) is None and count == summary['request_count']
        assert count == ((date.fromisoformat(endpoint)-date(2015,1,1)).days+1)*51
        aggregate = sha256(canonical(sorted((str(k), v) for k, v in seals.items()))).hexdigest()
        assert aggregate == summary['issue_ledger_sha256']
        counts[tag] = count; ledgers[tag] = aggregate
    native_scalars, vector_hash_checks = 0, 0
    outputs = {}
    for record in manifest['records']:
        with np.load(data / record['file'], allow_pickle=False) as a:
            assert tuple(a['names']) == NAMES
            tag, block, h = record['key'].split('_'); h = int(h)
            outputs[tag, block, h] = {name: a[name].copy() for name in ('bank19_s','bank19_v','bank19_i')}
            assert str(a['availability_kind'].item()) == 'SIMULATED_REPLAY_CONTRACT'
            for j, origin in enumerate(a['s']):
                feature = array_digest(np, {name: a[name][j:j+1] for name in ('z16','z19','ready16','ready19')})
                state = array_digest(np, {'state': a['state_at_query'][j:j+1], 'parameters': a['state_parameters']})
                for i, name in enumerate(NAMES):
                    row = issues[tag, str(origin), name, h]
                    assert row['denominator_hex'] == float(a['L_J'][j,i]).hex()
                    assert row['ready'] == bool(a['ready19'][j,i])
                    assert row['feature_hash'] == feature and row['state_hash'] == state
                    native_scalars += 1
                vector_hash_checks += 2
    journal_checks = 0
    for branch in manifest['branches']:
        tag, outer = branch['branch'], int(branch['endpoint'][:4])
        assert len(branch['warm_quarters']) == (outer-2015)*4
        for journal in branch['warm_quarters']:
            q = journal['quarter']; year, quarter = int(q[:4]), int(q[-1])
            ny, nq = (year+1, 1) if quarter == 4 else (year, quarter+1)
            cut = date(ny, 3*nq-2, 1)
            assert journal['cut'] == cut.isoformat() and journal['origin_rule'] == 'POSITIVE_RECEIPT_ONLY'
            next_block = str(outer) if ny == outer else f'{ny}Q{nq}'
            keys = []
            for h in H:
                packet = outputs[tag, next_block, h]
                for s, v, i in zip(packet['bank19_s'], packet['bank19_v'], packet['bank19_i']):
                    d = date.fromisoformat(str(s))
                    if d.year == year and (d.month-1)//3+1 == quarter:
                        k = (tag, str(s), NAMES[int(i)], h)
                        assert issues[k]['ready'] and str(s) < str(v) < cut.isoformat()
                        keys.append((k, str(v)))
            assert len(keys) == journal['generic_rows']
            assert sha256(canonical(sorted(keys))).hexdigest() == journal['teacher19_keys_sha256']
            journal_checks += 1
    assert native_scalars == 77010 and sum(counts.values()) == 111792
    return dict(passed=True, scope='DEV_LEDGER_SUPPORT_ONLY', civil_issue_counts=counts,
        native_denominator_scalars=native_scalars, vector_hash_checks=vector_hash_checks,
        teacher_journal_checks=journal_checks, ledger_sha256=ledgers,
        metrics_computed=0, extra_civil_scoring=False, raw_or_oracle_payload_reads=0,
        historical_ingestion_evidence=False, final_reads=0,
        primary_manifest_sha256=digest_file(data/'manifest.json'))


def self_test():
    assert list(expected_issue_order('full','2015-01-01'))[:3] == [
        ('full','2015-01-01',name,1) for name in NAMES[:3]]
    hashes = {k: 'a'*64 for k in ('feature_hash','state_hash','source_hash','parameter_hash')}
    row = dict(request=dict(branch='full',origin='2015-01-01',name=NAMES[0],h=1),
        issued_at='2015-01-01T06:00:00+00:00',status='OK',denominator_hex=float(1).hex(),ready=True,**hashes)
    assert parse_issue(canonical(row)+b'\n', ('full','2015-01-01',NAMES[0],1)) == row
    row['issued_at'] = '2015-01-01T09:00:00+00:00'
    try: parse_issue(canonical(row)+b'\n', ('full','2015-01-01',NAMES[0],1))
    except AssertionError: pass
    else: raise AssertionError('wrong timezone accepted')
    print('PASS synthetic support metadata/clock fixtures; no data imports')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--self-test',action='store_true')
    args = parser.parse_args()
    if args.self_test: self_test()
    else:
        result = check(); path = DOC/'support_validation.json'
        if path.exists(): assert json.loads(path.read_text()) == result
        else: path.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
        print('PASS actual DEV issue ledger/native-denominator/journal integrity; no quality metrics')

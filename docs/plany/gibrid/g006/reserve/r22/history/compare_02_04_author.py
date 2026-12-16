"""Own sealed S02/S04 technical comparison; no source or loss evaluation."""
import gzip
import hashlib
import json
from itertools import zip_longest
from pathlib import Path

HERE = Path(__file__).absolute().parent
OLD = HERE / 'own_S_E2016_02'
FAST = HERE / 'optimized/own_S_E2016_04'
EXPECTED = '343b1e4b9cc99d5611f315cbb162f804e12e50190b7b070cc4317c8cbf7263b8'


def sha(path):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError('ordinary own file required: ' + path.name)
    return json.loads(path.read_bytes())


def compare_stream(left, right, entry):
    """Byte identity is stronger than the registered field/interval tests."""
    kind = entry['kind']
    count = 0
    keys = set()
    logical = hashlib.sha256()
    with gzip.open(left, 'rb') as a, gzip.open(right, 'rb') as b:
        for la, lb in zip_longest(a, b):
            if la != lb:
                raise ValueError('first unequal line: %s %d' % (kind, count))
            logical.update(la)
            row = json.loads(la)
            count += 1
            if kind in ('issuance', 'labels'):
                key = tuple(row[k] for k in ('branch', 'block', 's', 'ticker'))
                if key in keys:
                    raise ValueError('duplicate own key')
                keys.add(key)
                if kind == 'issuance':
                    if len(row['pi']) != 17:
                        raise ValueError('menu width')
                    # Preserve and compare exact hex, never decimal reconstruction.
                    for x in [row['B'], row['X'], row['mu_old'], *row['pi'].values()]:
                        float.fromhex(x)
    if count != entry['rows'] or logical.hexdigest() != entry['logical_sha256']:
        raise ValueError('count/logical SHA mismatch')
    return {'kind': kind, 'branch': entry['branch'], 'block': entry['block'],
            'rows': count, 'keys': len(keys), 'exact_bytes': True,
            'logical_sha256': logical.hexdigest(), 'sha256': sha(left)}


def execute():
    if sha(OLD / 'RUN_PROTOCOL.json') != EXPECTED:
        raise ValueError('02 terminal protocol SHA')
    protocols = [read(p / 'RUN_PROTOCOL.json') for p in (OLD, FAST)]
    seals = [read(p / 'block_seal.json') for p in (OLD, FAST)]
    for folder, protocol, seal in zip((OLD, FAST), protocols, seals):
        if protocol['status'] != 'PASS_OWN_S_FROZEN' or protocol['E_opened'] != 0:
            raise ValueError('not terminal own S')
        if seal != protocol['seal'] or seal['E_opened'] != 0:
            raise ValueError('seal/protocol binding')
        if len(seal['blocks']) != 5 or seal['counters']['issued'] != 12427:
            raise ValueError('scope mismatch')
        for name, digest in protocol['files'].items():
            if Path(name).name != name or sha(folder / name) != digest:
                raise ValueError('protocol physical SHA: ' + name)
    if seals[0]['counters'] != seals[1]['counters']:
        raise ValueError('normative counters differ')
    a = {(r['kind'], r['branch'], r['block']): r for r in seals[0]['streams']}
    b = {(r['kind'], r['branch'], r['block']): r for r in seals[1]['streams']}
    if set(a) != set(b) or len(a) != 24:
        raise ValueError('sealed stream coverage')
    for x, y in zip(seals[0]['blocks'], seals[1]['blocks']):
        if x != y:
            raise ValueError('block boundaries/support/counters differ')
    results = []
    for key in sorted(a):
        if a[key] != b[key]:
            raise ValueError('sealed stream metadata differ: ' + str(key))
        name = '%s_%s_%s.jsonl.gz' % key
        results.append(compare_stream(OLD / name, FAST / name, a[key]))
    fast_freeze = read(FAST / 'OWN_FINAL_FREEZE.json')
    if fast_freeze['run_protocol_sha256'] != sha(FAST / 'RUN_PROTOCOL.json'):
        raise ValueError('04 final freeze binding')
    return {'status': 'PASS_OWN_S02_S04_EXACT', 'E_opened': 0,
            'source_reopened': False, 'losses_evaluated': False,
            'issued': 12427, 'blocks': 5, 'streams': results,
            'protocol02_sha256': sha(OLD / 'RUN_PROTOCOL.json'),
            'protocol04_sha256': sha(FAST / 'RUN_PROTOCOL.json'),
            'normative_counters_equal': True, 'block_metadata_equal': True,
            'code_and_resources_expected_different': True}


if __name__ == '__main__':
    print(json.dumps(execute(), ensure_ascii=False, sort_keys=True, indent=2))

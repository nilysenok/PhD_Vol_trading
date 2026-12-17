"""DEV-only opaque reference identity; never decodes forecast/target arrays."""
from hashlib import sha256
import json
from .a1_input840 import ROOT, DOC, frozen, digest
from .a1_native840 import expected_keys

IDENTITY = DOC/'QUALITY_REFERENCE_IDENTITY.json'


def opaque(path):
    value = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            value.update(chunk)
    return value.hexdigest()


def snapshot():
    paths = {name: ROOT/relative for name, relative in (
        ('source835', 'early_837/manifest.json'), ('r837', 'review_837/validation.json'),
        ('r838', 'review_838/fit_validation.json'), ('r839', 'review_839/fit_validation.json'))}
    documents = {}
    for name, path in paths.items():
        frozen(path); documents[name] = json.loads(path.read_text())
    expected = expected_keys()
    hashes = {'835': documents['source835']['native_source']}
    if set(hashes['835']) != expected:
        raise ValueError('A1_QUALITY_835_EXACT54')
    for round_no in ('837', '838', '839'):
        report = documents['r'+round_no]
        if report['passed'] is not True or report['files'] != 54:
            raise ValueError('A1_QUALITY_PRIOR_REFERENCE_PROOF')
        hashes[round_no] = {r['file'].removesuffix('.npz'): r['sha256'] for r in report['artifacts']}
        if set(hashes[round_no]) != expected or len(report['artifacts']) != 54:
            raise ValueError('A1_QUALITY_REFERENCE_EXACT54')
    records = {}
    for key in sorted(expected):
        legacy = ROOT/'early_828'/('evaluate_'+key+'.npz')
        frozen(legacy)
        rows = {'legacy': dict(path=str(legacy.relative_to(ROOT)), sha256=opaque(legacy))}
        for round_no in ('835', '837', '838', '839'):
            path = ROOT/('early_'+round_no)/(key+'.npz')
            value = opaque(path)
            if value != hashes[round_no][key]:
                raise ValueError('A1_QUALITY_REFERENCE_CHANGED:'+str(path))
            rows[round_no] = dict(path=str(path.relative_to(ROOT)), sha256=value)
        records[key] = rows
    return dict(scope='A1_DEV_QUALITY_REFERENCE_BYTES_ONLY', arrays=records,
                metadata_sha256={k: digest(v) for k, v in paths.items()},
                decoded_arrays=0, current_Y_reads=0, losses=0, final=0)


if __name__ == '__main__':
    import sys
    if sys.argv[1:] != ['--seal-metadata']:
        raise SystemExit('metadata only: --seal-metadata; no array decoding')
    frozen(__import__('pathlib').Path(__file__).resolve())
    value = snapshot()
    with IDENTITY.open('x') as out:
        json.dump(value, out, sort_keys=True, indent=2); out.write('\n')
    print('PASS: opaque identities54x5; decoded forecasts/targets/losses0')

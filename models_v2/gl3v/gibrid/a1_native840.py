"""DEV native adapter. Caller must pass A1 guard before invoking any reader."""
from hashlib import sha256
import json
from pathlib import Path
from .a1_input840 import REPO, ROOT, frozen, digest

NATIVE = ROOT/'civil_provider_dev/data'
REVIEW = ROOT/'civil_provider_dev_review/actual_validation.json'
SUPPORT = ROOT/'civil_provider_dev_actual_support/support_validation.json'
NAMES = ('AFLT', 'ALRS', 'HYDR', 'IRAO', 'LKOH', 'LSRG', 'MGNT', 'MOEX', 'MTLR',
         'MTSS', 'NVTK', 'OGKB', 'PHOR', 'RTKM', 'SBER', 'TATN', 'VTBR')
H = (1, 5, 22)


def expected_keys():
    return {f'{tag}_{block}_{h}' for tag, year in (('full', 2016), ('T2019', 2018))
            for block in [f'{y}Q{q}' for y in range(2015, year) for q in (1, 2, 3, 4)]+[str(year)]
            for h in H}


def opaque_hash(path):
    value = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            value.update(chunk)
    return value.hexdigest()


def preflight(permit):
    if permit['scope'] != 'A1_OWN_RAW_DEV_ONLY':
        raise ValueError('A1_PERMIT_SCOPE')
    if opaque_hash(permit['source_path']) != permit['source_file_sha256']:
        raise ValueError('A1_RAW_FILE_VERSION_CHANGED')
    manifest_path = NATIVE/'manifest.json'
    for path in (manifest_path, REVIEW, SUPPORT):
        frozen(path)
    manifest, review, support = (json.loads(p.read_text()) for p in (manifest_path, REVIEW, SUPPORT))
    if not (review['passed'] and review['files'] == 54 and review['bitwise_matrices'] == 216):
        raise ValueError('A1_NATIVE_ENGINEERING_PARITY')
    if not support['passed'] or support['primary_manifest_sha256'] != digest(manifest_path):
        raise ValueError('A1_NATIVE_SUPPORT_BINDING')
    if manifest['scope'] != 'CIVIL_OWN_LJ_DEV_PARITY_ONLY' or manifest['keys'] != 54:
        raise ValueError('A1_NATIVE_SCOPE')
    records = {row['key']: row for row in manifest['records']}
    if set(records) != expected_keys() or len(manifest['records']) != 54:
        raise ValueError('A1_EXACT_NATIVE54')
    for key, row in records.items():
        if row['file'] != key+'.npz' or opaque_hash(NATIVE/row['file']) != row['sha256']:
            raise ValueError('A1_NATIVE_ARTIFACT_CHANGED:'+key)
    return records, digest(manifest_path)


def block(records, tag, block_name, warm):
    import numpy as np
    out = []
    for h in H:
        key = f'{tag}_{block_name}_{h}'
        if key not in records:
            raise ValueError('A1_UNKNOWN_NATIVE_KEY')
        path = NATIVE/records[key]['file']
        if opaque_hash(path) != records[key]['sha256']:
            raise ValueError('A1_NATIVE_CHANGED_AT_READ')
        with np.load(path, allow_pickle=False) as data:
            if tuple(data['names']) != NAMES or int(data['h']) != h:
                raise ValueError('A1_NATIVE_NAME_H_JOIN')
            if str(data['tag']) != tag or str(data['block']) != block_name:
                raise ValueError('A1_NATIVE_BRANCH_BLOCK_JOIN')
            row = dict(key=key, s=data['s'].copy(), LJ=data['L_J'].copy(),
                       source_sha=records[key]['sha256'])
            if warm:
                row.update(mask=data['mask19'].copy(), v=data['v'].copy())
        if row['LJ'].shape != (len(row['s']), 17) or not np.isfinite(row['LJ']).all() or not (row['LJ'] > 0).all():
            raise ValueError('A1_NATIVE_ANCHOR')
        if out:
            np.testing.assert_array_equal(row['s'], out[0]['s'])
        out.append(row)
    return out


def compare_frame_keys(frame, tag, permit):
    if tag not in ('full', 'T2019'):
        raise ValueError('A1_KEY_BRANCH')
    rows = sorted((str(row.date.date()), str(row.ticker))
                  for row in frame[['date', 'ticker']].itertuples(index=False))
    if len(set(rows)) != len(rows):
        raise ValueError('A1_NUMERIC_READER_DUPLICATE_KEY')
    raw = ''.join(d+','+name+'\n' for d, name in rows).encode()
    reference = permit['keys_prefixes'][tag]
    if len(rows) != reference['rows'] or sha256(raw).hexdigest() != reference['keys_sha256']:
        raise ValueError('A1_NUMERIC_READER_KEY_PROJECTION_MISMATCH')

"""Separate HEAD caller lock on top of immutable A1 process77 authorization."""
from hashlib import sha256
import json
from pathlib import Path
from .a1_input840 import REPO, ROOT, DOC, frozen, digest, preflight as base

INPUT = ROOT/'early_840_A1_inputs'
OUT = ROOT/'early_840_A1'


def opaque(path):
    value = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            value.update(chunk)
    return value.hexdigest()


def preflight(caller):
    permit = base('head', caller)
    auth_path = DOC/'HEAD_READ_AUTH.json'
    auth = json.loads(auth_path.read_text())
    review = json.loads((REPO/auth['independent_static_review']).read_text())
    lock_path = DOC/'HEAD_CALLER_CODE_LOCK.json'
    frozen(lock_path)
    lock = json.loads(lock_path.read_text())
    if not (lock['scope'] == 'A1_HEAD_CALLER_ONLY' and
            lock['base_process_lock_sha256'] == digest(DOC/'SOURCE_CODE_LOCK.json') and
            auth['head_caller_code_lock_sha256'] == digest(lock_path) and
            review['head_caller_code_lock_sha256'] == digest(lock_path)):
        raise ValueError('A1_HEAD_CALLER_LOCK_BINDING')
    for relative, expected in lock['files'].items():
        path = REPO/relative
        frozen(path)
        if digest(path) != expected:
            raise ValueError('A1_HEAD_CALLER_CHANGED:'+relative)
    manifest_path = INPUT/'manifest.json'
    proof_path = REPO/auth['process_independent_review']
    for path in (manifest_path, proof_path):
        frozen(path)
    manifest, proof = json.loads(manifest_path.read_text()), json.loads(proof_path.read_text())
    if not (proof['passed'] is True and proof['global_potential_passed'] is True and
            proof['files'] == 54 and len(proof['potential_gates']) == 6 and
            all(r['passed'] is True for r in proof['potential_gates']) and
            proof['rank_spectra'] is True and proof['immutable_teacher_versions'] is True and
            proof['correct_h_native_anchor'] is True and
            proof['primary_manifest_sha256'] == digest(manifest_path) and
            proof['source_code_lock_sha256'] == permit['source_code_lock_sha256'] and
            proof['process_auth_sha256'] == digest(DOC/'READ_AUTH.json') and
            auth['process_independent_review_sha256'] == digest(proof_path) and
            review['process_independent_review_sha256'] == digest(proof_path)):
        raise ValueError('A1_HEAD_INDEPENDENT_PROCESS_BINDING')
    if any(proof[k] for k in ('head_fit', 'current_Y_reads', 'quality')):
        raise ValueError('A1_HEAD_PROCESS_SCOPE')
    if manifest['passed'] is not True or len(manifest['gates']) != 6 or not all(g['passed'] is True for g in manifest['gates']):
        raise ValueError('A1_HEAD_REQUIRES_POTENTIAL6_OF6')
    from .a1_native840 import expected_keys
    records = manifest['arrays']
    if set(records) != expected_keys() or {p.name for p in INPUT.glob('*.npz')} != {k+'.npz' for k in records}:
        raise ValueError('A1_HEAD_EXACT54_INPUTS')
    for key, row in records.items():
        if row['file'] != key+'.npz' or opaque(INPUT/row['file']) != row['sha256']:
            raise ValueError('A1_HEAD_PROCESS_FILE_CHANGED:'+key)
    native_path = ROOT/'civil_provider_dev/data/manifest.json'
    frozen(native_path)
    native = json.loads(native_path.read_text())
    if manifest['native_manifest_sha256'] != digest(native_path):
        raise ValueError('A1_HEAD_NATIVE_MANIFEST_CHANGED')
    native_records = {r['key']: r for r in native['records']}
    if set(native_records) != expected_keys():
        raise ValueError('A1_HEAD_NATIVE54')
    for key, row in native_records.items():
        if row['file'] != key+'.npz' or opaque(native_path.parent/row['file']) != row['sha256']:
            raise ValueError('A1_HEAD_NATIVE_FILE_CHANGED:'+key)
    permit.update(head_caller_code_lock_sha256=digest(lock_path),
                  process_manifest_sha256=digest(manifest_path),
                  process_independent_review_sha256=digest(proof_path))
    return permit, records, native

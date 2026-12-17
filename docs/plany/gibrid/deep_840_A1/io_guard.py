"""Metadata/opaque-byte gate for the SAME released A1 QUALITY authorization."""
import json
from models_v2.gl3v.gibrid.a1_input840 import REPO, ROOT, DOC, digest, frozen

HERE = ROOT/'deep_840_A1'
OUT = HERE/'diagnostics'
LOCK = HERE/'IO_CODE_LOCK.json'
REVIEW = ROOT/'review_840_A1/deep_io_validation.json'


def metadata_gate(lock, review, pure, auth):
    if not (lock['scope'] == 'A1_FIXED_DEEP_DIAGNOSTICS_ONLY' and
            review['passed'] is True and review['preparation_only'] is True and
            review['io_code_lock_sha256'] == digest(LOCK) and
            review['pure_code_lock_sha256'] == digest(HERE/'CODE_LOCK.json') and
            pure['passed'] is True and pure['preparation_only'] is True and
            pure['code_lock_sha256'] == digest(HERE/'CODE_LOCK.json')):
        raise ValueError('A1_DEEP_INDEPENDENT_CODE_BINDING')
    auth_sha = digest(DOC/'QUALITY_READ_AUTH.json')
    if not (lock['same_quality_auth_sha256'] == auth_sha and
            review['same_quality_auth_sha256'] == auth_sha):
        raise ValueError('A1_DEEP_SAME_QUALITY_AUTH_BINDING')
    if not (auth.get('deep_allowed') is True and
            auth.get('deep_scope') == 'A1_FIXED_DEEP_DIAGNOSTICS_ONLY' and
            auth.get('deep_pure_code_lock_sha256') == digest(HERE/'CODE_LOCK.json')):
        raise ValueError('A1_DEEP_NOT_INCLUDED_IN_SAME_QUALITY_GRANT')
    for record in (review, pure):
        if any(record.get(k, 0) for k in ('actual_source_reads', 'actual_HEAD_reads',
                'actual_Y_reads', 'actual_loss_reads', 'model_fits', 'new_forecasts')):
            raise ValueError('A1_DEEP_PREPARATION_SCOPE')


def receipt_gate(receipt, permit, exposure, keys):
    if not (receipt['scope'] == 'A1_DEV_QUALITY_ONLY' and receipt['permit'] == permit and
            receipt['counter_before'] == 226166 and receipt['ledger_rows'] == 1080 and
            receipt['counter_after'] == 227246 and receipt['significance_computed'] == 0 and
            receipt['final_panels_read'] == 0 and len(exposure) == 54):
        raise ValueError('A1_DEEP_REQUIRES_COMPLETED_SAME_QUALITY_RELEASE')
    if [r['key'] for r in exposure] != sorted(keys):
        raise ValueError('A1_DEEP_EXACT54_EXPOSURES')
    for number, row in enumerate(exposure, 1):
        if row['ledger_rows'] != 20 or row['counter_after'] != 226166+20*number:
            raise ValueError('A1_DEEP_QUALITY_EXPOSURE_COUNTER')


def preflight(caller):
    frozen(LOCK)
    lock = json.loads(LOCK.read_text())
    for relative, expected in lock['files'].items():
        path = REPO/relative
        frozen(path)
        if digest(path) != expected:
            raise ValueError('A1_DEEP_CALLER_CHANGED:'+relative)
    for path in (REVIEW, HERE/'CODE_LOCK.json', ROOT/'review_840_A1/deep_pure_validation.json'):
        frozen(path)
    from models_v2.gl3v.gibrid.a1_quality_guard840 import preflight as quality, AUTH, OUT as quality_out
    permit, heads, references, native = quality(caller)
    auth, review, pure = (json.loads(p.read_text()) for p in
        (AUTH, REVIEW, ROOT/'review_840_A1/deep_pure_validation.json'))
    metadata_gate(lock, review, pure, auth)
    from models_v2.gl3v.gibrid.a1_head_guard840 import INPUT, opaque
    manifest_path = INPUT/'manifest.json'
    process = json.loads(manifest_path.read_text())
    if digest(manifest_path) != permit['base_head_permit']['process_manifest_sha256']:
        raise ValueError('A1_DEEP_PROCESS_MANIFEST_CHANGED')
    if set(process['arrays']) != set(heads) or len(heads) != 54:
        raise ValueError('A1_DEEP_EXACT54_PROCESS_HEAD_JOIN')
    receipt_path, exposure_path = quality_out/'QUALITY_RECEIPT.json', quality_out/'EXPOSURE.jsonl'
    for path in (receipt_path, exposure_path):
        frozen(path)
    if not (digest(receipt_path) == lock['quality_receipt_sha256'] == review['quality_receipt_sha256'] and
            digest(exposure_path) == lock['quality_exposure_sha256'] == review['quality_exposure_sha256']):
        raise ValueError('A1_DEEP_INDEPENDENT_QUALITY_RELEASE_BINDING')
    receipt = json.loads(receipt_path.read_text())
    exposure = [json.loads(line) for line in exposure_path.read_text().splitlines()]
    receipt_gate(receipt, permit, exposure, heads)
    if opaque(exposure_path) != receipt['exposure_sha256']:
        raise ValueError('A1_DEEP_QUALITY_EXPOSURE_CHANGED')
    if set(receipt['outputs_sha256']) != {'ledger.csv', 'groups.csv', 'days.csv', 'decision.csv'}:
        raise ValueError('A1_DEEP_QUALITY_OUTPUT_SET')
    for name, sha in receipt['outputs_sha256'].items():
        if opaque(quality_out/name) != sha:
            raise ValueError('A1_DEEP_QUALITY_OUTPUT_CHANGED:'+name)
    evidence = dict(scope='A1_FIXED_DEEP_DIAGNOSTICS_ONLY', same_quality_permit=permit,
        quality_receipt_sha256=digest(receipt_path), quality_exposure_sha256=digest(exposure_path),
        io_code_lock_sha256=digest(LOCK), io_review_sha256=digest(REVIEW),
        pure_code_lock_sha256=digest(HERE/'CODE_LOCK.json'),
        pure_review_sha256=digest(ROOT/'review_840_A1/deep_pure_validation.json'))
    return evidence, heads, process['arrays'], references, native, {r['key']: r for r in exposure}

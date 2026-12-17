"""Opaque DEV lineage only: no NPZ/JSONL payload or source-value decoding."""
from hashlib import sha256
import json
from pathlib import Path
from .a1_input840 import REPO, ROOT, frozen, digest
from .a1_native840 import expected_keys, NAMES

DOC = ROOT/'prospective_841'
IDENTITY = DOC/'NATIVE_LINEAGE_IDENTITY.json'
METADATA = (
    'early_837/manifest.json', 'review_835/input_validation.json',
    'review_831/input_validation.json', 'revision_831/anchor_audit.json',
    'civil_provider_dev/data/manifest.json',
    'civil_provider_dev_review/actual_validation.json',
    'civil_provider_dev_actual_support/support_validation.json',
    'source_s01_canonical_keys/KEYS_VERDICT.json',
    'source_s01_canonical_keys/BYTE_IDENTITY.json',
    'source_s01_canonical_keys_review/actual_validation.json',
)


def opaque(path):
    value = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            value.update(chunk)
    return value.hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError('OPTIONS841_LINEAGE:'+reason)


def snapshot():
    docs = {}
    for relative in METADATA:
        path = ROOT/relative
        frozen(path)
        docs[relative] = json.loads(path.read_text())
    for relative in ('review_835/input_validation.json', 'review_831/input_validation.json',
                     'revision_831/anchor_audit.json'):
        proof = docs[relative]
        require(proof['passed'] is True and proof['files'] == 54, relative)
    require(docs['revision_831/anchor_audit.json']['current_y_read'] is False, 'old_anchor_scope')
    native = docs['civil_provider_dev/data/manifest.json']
    proof = docs['civil_provider_dev_review/actual_validation.json']
    support = docs['civil_provider_dev_actual_support/support_validation.json']
    require(native['scope'] == 'CIVIL_OWN_LJ_DEV_PARITY_ONLY' and native['keys'] == 54, 'civil_scope')
    require(proof['passed'] is True and proof['files'] == 54 and proof['bitwise_matrices'] == 216
            and proof['raw_DEV_physical_calendar'] is True
            and proof['immutable_teacher_denominators_checked'] is True, 'native_proof')
    require(proof['scope'] == 'CIVIL_DEV_ENGINEERING_PARITY_ONLY' and
            not any(proof[k] for k in ('metrics_computed', 'oracle_as_input',
                                      'source_model_admission', 'final_admission')), 'native_proof_scope')
    require(support['passed'] is True and support['primary_manifest_sha256'] ==
            digest(ROOT/'civil_provider_dev/data/manifest.json'), 'ledger_support')
    require(support['scope'] == 'DEV_LEDGER_SUPPORT_ONLY' and
            not any(support[k] for k in ('extra_civil_scoring', 'final_reads', 'metrics_computed')),
            'ledger_support_scope')
    require(not any(native[k] for k in ('final_panels_read', 'metrics_computed', 'oracle_as_input')),
            'civil_numeric_scope')
    keys = docs['source_s01_canonical_keys/KEYS_VERDICT.json']
    independent = docs['source_s01_canonical_keys_review/actual_validation.json']
    identity = docs['source_s01_canonical_keys/BYTE_IDENTITY.json']
    require(keys['passed'] is True and keys['keys_metadata_admitted'] is True and
            keys['source_completeness_admitted'] is True and keys['source_quality_drop'] is False,
            'canonical_admission')
    require(keys['scope'] == 'S01_CANONICAL_KEYS_AS_STORED_DEV_ONLY' and
            keys['columns'] == ['date', 'ticker'] and keys['endpoints'] == ['2016-12-31', '2018-12-31']
            and keys['completeness'] == 'AS_STORED_ONLY'
            and keys['declared_coverage_start'] == '2014-01-01'
            and keys['fixed17'] == list(NAMES), 'canonical_domain')
    require(not any(keys[k] for k in ('true_market_completeness', 'actual_delivery_claim',
                                     'numeric_read_authorized')), 'canonical_scope')
    require(independent['passed'] is True and independent['keys_projection_verified'] is True
            and independent['source_verdict_sha256'] == digest(ROOT/'source_s01_canonical_keys/KEYS_VERDICT.json'),
            'independent_keys')
    require(keys['source_identity_receipt_sha256'] == digest(ROOT/'source_s01_canonical_keys/BYTE_IDENTITY.json')
            and identity['source_path'] == keys['source_path']
            and identity['source_file_sha256'] == keys['source_file_sha256'], 'raw_identity')
    source_metadata = REPO/keys['source_metadata']
    frozen(source_metadata)
    require(digest(source_metadata) == keys['source_metadata_sha256'], 'raw_source_metadata')
    for relative, expected in identity['sealed_code_chain_sha256'].items():
        path = REPO/relative
        frozen(path)
        require(digest(path) == expected, 'path_resolver:'+relative)
    require(opaque(keys['source_path']) == keys['source_file_sha256'], 'raw_bytes')
    expected = expected_keys()
    parent = docs['early_837/manifest.json']['native_source']
    civil = {r['key']: r for r in native['records']}
    require(set(parent) == set(civil) == expected and len(native['records']) == 54, 'exact54')
    checked = {r['key']: r['sha256'] for r in proof['artifacts']}
    require(len(proof['artifacts']) == 54 and checked ==
            {key: row['sha256'] for key, row in civil.items()}, 'native_proof_artifacts')
    records = {}
    for key in sorted(expected):
        rows = {}
        for label, relative, expected_sha in (
            ('native835', f'early_835/{key}.npz', parent[key]),
            ('civil_native', f'civil_provider_dev/data/{key}.npz', civil[key]['sha256']),
            ('legacy_private_active', f'early_828/{key}_Q.npz', None),
        ):
            require(label != 'civil_native' or civil[key]['file'] == key+'.npz', 'civil_filename')
            value = opaque(ROOT/relative)
            require(expected_sha is None or value == expected_sha, 'artifact:'+relative)
            rows[label] = dict(path=relative, sha256=value)
        rows['legacy_private_active']['allowed_fields'] = ['active']
        records[key] = rows
    ledgers = {}
    require(len(native['branches']) == 2, 'exact2branch_headers')
    for branch in native['branches']:
        tag = branch['branch']
        require((tag, branch['endpoint']) in (('full', '2016-12-31'), ('T2019', '2018-12-31')),
                'ledger_endpoint')
        relative = f'civil_provider_dev/data/{tag}_civil_issues.jsonl'
        value = opaque(ROOT/relative)
        require(value == branch['append_log_sha256'], 'ledger_bytes')
        require(branch['issue_ledger_sha256'] == support['ledger_sha256'][tag], 'ledger_key_seal_digest')
        ledgers[tag] = dict(path=relative, sha256=value,
            key_seal_digest=branch['issue_ledger_sha256'], request_count=branch['request_count'])
    require(set(ledgers) == {'full', 'T2019'}, 'exact2ledgers')
    return dict(scope='OPTIONS841_DEV_OPAQUE_LINEAGE_ONLY', records=records, ledgers=ledgers,
        metadata_sha256={relative: digest(ROOT/relative) for relative in METADATA},
        source_path=keys['source_path'], source_file_sha256=keys['source_file_sha256'],
        keys_prefixes=keys['prefixes'], fixed17=keys['fixed17'], decoded_arrays=0,
        source_values_decoded=0, current_Y_reads=0, fits=0, losses=0)


if __name__ == '__main__':
    import sys
    if sys.argv[1:] != ['--seal-metadata']:
        raise SystemExit('metadata only: --seal-metadata')
    frozen(Path(__file__).resolve())
    value = snapshot()
    with IDENTITY.open('x') as out:
        json.dump(value, out, sort_keys=True, indent=2)
        out.write('\n')
    print('PASS opaque54x3 +2ledgers/raw bytes; no array/value decoding')

"""Independent production DEV validation gate under the existing root grant."""
from pathlib import Path
from hashlib import sha256
import json
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3];DOC=HERE.parent/'civil_provider_production_dev'


def digest(path):
    value=sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):value.update(chunk)
    return value.hexdigest()


def authorize(args):
    if not args.actual_root_authorized:raise ValueError('INDEPENDENT_PRODUCTION_DEV_NOT_GRANTED')
    from ..civil_provider_production_dev.guard import preflight,require,frozen,expected_keys
    permit=preflight();require(permit)
    for name in ('actual_guard.py','actual_check.py','actual_clock.py','actual_compare.py','actual_cache.py'):frozen(HERE/name)
    frozen(HERE.parent/'civil_provider_dev_review/raw_check.py')
    grant=DOC/'ROOT_DEV_GRANT.json'
    if not args.grant_sha256 or digest(grant)!=args.grant_sha256:raise ValueError('ROOT_DEV_GRANT_CHANGED')
    primary=DOC/'data';mp=primary/'manifest.json'
    if not args.manifest_sha256 or digest(mp)!=args.manifest_sha256:raise ValueError('PRIMARY_COMPLETE_MANIFEST_CHANGED')
    manifest=json.loads(mp.read_text());lock=json.loads((DOC/'SOURCE_CODE_LOCK.json').read_text())
    assert manifest['scope']=='PRODUCTION_DATED_ROUTER_DEV_PARITY_ONLY' and manifest['purpose_seal']==permit.lock_sha256
    assert manifest['availability_policy']=='DATED_DAILYBAR_REPLAY_V1' and manifest['real_sealed_FrozenLJ_audit_factory'] is True
    assert manifest['keys']==54 and manifest['selected_matrices']==216 and manifest['metrics_computed']==manifest['final_panels_read']==0
    assert manifest['oracle_as_input'] is False
    oracle=HERE.parent/'civil_provider_dev/data';meta=oracle/'manifest.json';frozen(meta)
    assert digest(meta)==lock['oracle_manifest_validator_only_sha256']
    reference=json.loads(meta.read_text());a={r['key']:r for r in manifest['records']};b={r['key']:r for r in reference['records']}
    expected=expected_keys()
    assert len(manifest['records'])==len(reference['records'])==54 and set(a)==set(b)==expected
    assert {p.stem for p in primary.glob('*.npz')}==expected
    assert {k:r['sha256'] for k,r in b.items()}==lock['oracle_records_validator_only']
    for key in expected:
        for folder,row in ((primary,a[key]),(oracle,b[key])):
            assert row['file']==key+'.npz' and digest(folder/row['file'])==row['sha256']
    proof_path=HERE.parent/'civil_provider_dev_review/actual_validation.json';frozen(proof_path)
    proof=json.loads(proof_path.read_text())
    assert proof['passed'] and proof['files']==54 and proof['forecast_values']==308040 and proof['state_checks']==918
    assert proof['raw_DEV_physical_calendar'] and proof['immutable_teacher_denominators_checked'] and proof['metrics_computed']==0
    assert {r['key']:r['sha256'] for r in proof['artifacts']}=={k:r['sha256'] for k,r in b.items()}
    assert len(manifest['branches'])==2 and {r['branch'] for r in manifest['branches']}=={'full','T2019'}
    for row in manifest['branches']:
        assert row['endpoint']=={'full':'2016-12-31','T2019':'2018-12-31'}[row['branch']]
        assert digest(primary/(row['branch']+'_clock_teacher_audit.json'))==row['audit_sha256']
    coverage=json.loads((DOC/'SOURCE_COVERAGE.json').read_text())
    assert digest(Path(coverage['source_path']))==coverage['source_file_sha256']
    return permit,manifest,a,b,coverage,digest(proof_path)

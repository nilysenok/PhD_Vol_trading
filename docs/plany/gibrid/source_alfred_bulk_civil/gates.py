"""Frozen civil collection guard; finite equivalence is distinct from strict parity."""
from hashlib import sha256
import json,subprocess
from .spec import ROOT,PLAN,SERIES

REPO=ROOT.parents[3]
DEPENDENCIES=('docs/plany/gibrid/source_alfred_bulk_pilot/contract.py',
              'docs/plany/gibrid/source_alfred_bulk_pilot/transport.py')
PRIMARY=('spec.py','schema.py','journal.py','http.py','engine.py','gates.py','archive.py',
         'table.py','cli.py','synthetic.py','finite_synthetic.py','PLAN.md','ROOT_GRANT_SCHEMA.md')
PLAN_FILES=('PLAN.md','manifest.json','BATCHES.csv','KEYS.csv','ORIGINS.csv','build_plan.py')


def frozen(path):
    assert path.read_bytes()==subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(REPO))],cwd=REPO)


def finite(verdict,series):
    assert verdict['passed'] is True and verdict['series']==series
    assert verdict['certificate']=='FINITE_STATE_EQUIVALENCE_LAST_KNOWN_FINITE_21D'
    assert verdict['vintages']==['2014-06-07','2018-01-03']
    assert verdict['bulk_window']==['2014-05-17','2018-01-03']
    for key in ('exact_finite_date_sets','exact_decimal_values','full_reference_windows',
                'future_cells_missing_tokens','selected_state_api_equal'):
        assert verdict[key] is True
    for key in ('raw_statuses_equated','outside_reference_numeric_cells_parsed','fill_performed',
                'source_model_admission','predictor_admission'):
        assert verdict[key] is False
    assert verdict['network_requests']==0
    assert {r['vintage'] for r in verdict['reference_windows']}=={'2014-06-07','2018-01-03'}
    for key in ('zip_sha256','reference_bindings_sha256','code_digest'):
        assert len(verdict[key])==64
    # No condition on strict_grid_parity=True: the lossy API has a separate claim.


def bound(binding):
    path=REPO/binding['path'];frozen(path)
    assert sha256(path.read_bytes()).hexdigest()==binding['sha256']
    return json.loads(path.read_text())


def guard():
    for name in PRIMARY:frozen(ROOT/name)
    for name in PLAN_FILES:frozen(PLAN/name)
    review=ROOT.parent/'source_alfred_bulk_civil_review/validation.json';frozen(review)
    check=json.loads(review.read_text());assert check['passed'] is True and check['network_calls']==0
    for name in PRIMARY:assert sha256((ROOT/name).read_bytes()).hexdigest()==check['primary_sha256'][name]
    for relative in DEPENDENCIES:
        path=REPO/relative;frozen(path)
        assert sha256(path.read_bytes()).hexdigest()==check['dependency_sha256'][relative]
    for name in PLAN_FILES:assert sha256((PLAN/name).read_bytes()).hexdigest()==check['plan_sha256'][name]
    registry=ROOT/'finite_registry.json';frozen(registry)
    bindings=json.loads(registry.read_text());assert set(bindings)==set(SERIES)
    for series,binding in bindings.items():
        certificate=bound(binding['finite_certificate']);finite(certificate,series)
        if series=='VIXCLS':
            strict=bound(binding['original_strict_result'])
            assert certificate['original_strict_result_sha256']==binding['original_strict_result']['sha256']
            assert strict['series']==series and strict['passed'] is False
        metadata=bound(binding['metadata_verdict'])
        assert metadata['passed'] is True and metadata['numeric_values_parsed'] is False
        independent=bound(binding['independent_actual_validation'])
        assert independent['passed'] is True and independent['actual_source_only'] is True
        assert independent['exact_finite_maps_equal'] is True
        assert independent['selected_states_equal'] is True and independent['full_reference_windows'] is True
        assert independent['primary_result_sha256']==binding['finite_certificate']['sha256']
        assert independent['ZIP_sha256']==certificate['zip_sha256']
        assert independent['source_model_admission'] is False and independent['predictor_admission'] is False
        assert independent['network_requests']==0 and independent['RussianY_or_forecast_reads']==0
        assert independent['outside_reference_numeric_values_parsed'] is False
        independent_review=REPO/binding['independent_actual_review']['path'];frozen(independent_review)
        assert sha256(independent_review.read_bytes()).hexdigest()==binding['independent_actual_review']['sha256']
    provenance=dict(code_sha256={n:sha256((ROOT/n).read_bytes()).hexdigest() for n in PRIMARY},
        finite_registry_sha256=sha256(registry.read_bytes()).hexdigest(),
        independent_review_sha256=sha256(review.read_bytes()).hexdigest(),
        civil_manifest_sha256=sha256((PLAN/'manifest.json').read_bytes()).hexdigest())
    grant=ROOT/'ROOT_COLLECTION_GRANT.json';frozen(grant);permission=json.loads(grant.read_text())
    assert permission['root_authorized'] is True and permission['scope']=='CIVIL3334_SOURCE_METADATA_ONLY'
    assert permission['cli_flag']=='--collect-civil-root-authorized'
    assert permission['provenance']==provenance
    assert permission['request_cap']==58 and permission['body_byte_cap']==15794810
    assert permission['origins']==1667 and permission['keys']==3334 and permission['carriers']==28
    assert permission['source_model_admission'] is False and permission['predictor_admission'] is False
    provenance['root_grant_sha256']=sha256(grant.read_bytes()).hexdigest()
    return provenance

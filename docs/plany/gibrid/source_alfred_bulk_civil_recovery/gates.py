"""Frozen independent recovery review + explicit grant, before cookie/network I/O."""
from hashlib import sha256
import json
from .spec import ROOT,OLD,REUSED,RETRY,remaining,TOTAL_CAP,REQUEST_CAP
from .inputs import snapshot
from ..source_alfred_bulk_civil.gates import frozen,guard as original_guard

PRIMARY=('spec.py','inputs.py','context.py','journal.py','http.py','engine.py','gates.py',
         'cli.py','synthetic.py','PLAN.md','ROOT_GRANT_SCHEMA.md')


def guard():
    original=original_guard()  # immutable original source/code/admission/grant
    for name in PRIMARY:frozen(ROOT/name)
    path=ROOT/'old_bindings.json';frozen(path);binding=json.loads(path.read_text())
    assert snapshot()==binding,'old work exact set/SHA seal failed'
    review=ROOT.parent/'source_alfred_bulk_civil_recovery_review/validation.json';frozen(review)
    verdict=json.loads(review.read_text());assert verdict['passed'] and verdict['network_calls']==0
    for name in PRIMARY:assert sha256((ROOT/name).read_bytes()).hexdigest()==verdict['primary_sha256'][name]
    assert verdict['old_bindings_sha256']==sha256(path.read_bytes()).hexdigest()
    provenance=dict(code_sha256={n:sha256((ROOT/n).read_bytes()).hexdigest() for n in PRIMARY},
        old_bindings_sha256=sha256(path.read_bytes()).hexdigest(),
        independent_review_sha256=sha256(review.read_bytes()).hexdigest(),original=original)
    grant=ROOT/'ROOT_RECOVERY_GRANT.json';frozen(grant);permission=json.loads(grant.read_text())
    assert permission['root_authorized'] is True and permission['scope']=='CIVIL3334_RECOVERY_V2_METADATA_ONLY'
    assert permission['cli_flag']=='--recover-civil-v2-root-authorized'
    assert permission['provenance']==provenance
    assert permission['request_cap_new']==REQUEST_CAP and permission['body_byte_cap_new']==TOTAL_CAP
    assert permission['inherited_requests']==10 and permission['inherited_bytes']==648308
    assert permission['reused']==list(REUSED) and permission['retry']==RETRY
    assert permission['first_requests']==[r['batch_id'] for r in remaining() if r['batch_id']!=RETRY]
    assert permission['source_model_admission'] is False and permission['predictor_admission'] is False
    provenance['root_grant_sha256']=sha256(grant.read_bytes()).hexdigest()
    return binding,provenance

"""Consume the ONE shared AS_STORED keys proof; never collect keys again."""
from datetime import date
import json
from . import guard as G
Stop=G.Stop

def verify():
    p=G.DOC/'SOURCE_COVERAGE.json';x=json.loads(p.read_text());G.frozen(p)
    if x.get('admitted') is not True:raise Stop('STOP_SHARED_KEYS_COVERAGE_PENDING')
    if x.get('scope')!='S01_CANONICAL_KEYS_AS_STORED_DEV_ONLY' or x.get('completeness')!='AS_STORED_ONLY':raise Stop('STOP_COVERAGE_SCOPE')
    universe=json.loads((G.DOC/'UNIVERSE.json').read_text())
    for key in ('source_metadata','source_metadata_sha256','universe_sha256'):
        if x.get(key)!=universe[key]:raise Stop('STOP_COVERAGE_REGISTRATION')
    proof=G.ROOT/x['independent_verdict'];signature=G.ROOT/x['independent_key_signature']
    for file,field in [(proof,'independent_verdict_sha256'),(signature,'independent_key_signature_sha256')]:
        G.frozen(file)
        if G.digest(file)!=x[field]:raise Stop('STOP_SHARED_KEY_PROOF_SHA')
    v=json.loads(proof.read_text());s=json.loads(signature.read_text())
    expected=dict(passed=True,keys_metadata_admitted=True,source_completeness_admitted=True,scope=x['scope'],completeness='AS_STORED_ONLY',
        availability_policy='DATED_DAILYBAR_REPLAY_V1',availability_is_declared_replay_assumption=True,
        source_helper='models_v2.gl3v.gibrid.screen591.source',columns=['date','ticker'],endpoints=['2016-12-31','2018-12-31'],
        fixed17=universe['names'],universe_sha256=universe['universe_sha256'],source_path=x['source_path'],source_file_sha256=x['source_file_sha256'],source_identity_receipt_sha256=x['source_identity_receipt_sha256'],
        source_metadata=x['source_metadata'],source_metadata_sha256=x['source_metadata_sha256'],projected_row_scope='STORED_DATED_KEYS_IN_STUDY_DOMAIN',
        prior_is_study_domain_declaration=True,global_null_date_audit=False,null_dates_not_assigned_to_period=True,
        required_prior_start=x['required_prior_start'],declared_coverage_start=x['declared_coverage_start'],declared_coverage_end=x['declared_coverage_end'],
        true_market_completeness=False,market_absence_claim=False,actual_delivery_claim=False,historical_machine_ingestion_claim=False,
        numeric_read_authorized=False,model_admission=False,RV_jump_Y_decodes=0)
    if any(type(v.get(k)) is not type(value) or v[k]!=value for k,value in expected.items()):raise Stop('STOP_SHARED_KEY_VERDICT_SCOPE')
    signed=dict(passed=True,keys_projection_verified=True,scope=x['scope'],projected_row_scope='STORED_DATED_KEYS_IN_STUDY_DOMAIN',
        global_null_date_audit=False,null_dates_not_assigned_to_period=True,source_verdict_sha256=G.digest(proof),source_file_sha256=v['source_file_sha256'],source_identity_receipt_sha256=v['source_identity_receipt_sha256'],completeness='AS_STORED_ONLY',
        fixed17=v['fixed17'],universe_sha256=v['universe_sha256'],columns=['date','ticker'],RV_jump_Y_decodes=0,
        numeric_read_authorized=False,model_admission=False,market_absence_claim=False,actual_delivery_claim=False)
    if any(type(s.get(k)) is not type(value) or s[k]!=value for k,value in signed.items()):raise Stop('STOP_INDEPENDENT_KEY_SIGNATURE')
    if date.fromisoformat(x['declared_coverage_start'])>date.fromisoformat(x['required_prior_start']):raise Stop('STOP_COVERAGE_LEFT_UNKNOWN')
    for tag,end in [('full','2016-12-31'),('T2019','2018-12-31')]:
        if date.fromisoformat(x['declared_coverage_end'][tag])<date.fromisoformat(end):raise Stop('STOP_COVERAGE_RIGHT_UNKNOWN')
        prefix=v['prefixes'][tag];independent=s['prefixes'][tag]
        for field in ('rows','keys_sha256','keyfile_sha256','start','end'):
            if prefix[field]!=independent[field]:raise Stop('STOP_SIGNED_PREFIX_IDENTITY')
        keyfile=G.ROOT/prefix['keyfile'];G.frozen(keyfile)
        if G.digest(keyfile)!=prefix['keyfile_sha256']:raise Stop('STOP_CANONICAL_KEYFILE_SHA')
    return p,proof,signature

def verify_source_bytes(permit):
    """After numerical DEV root grant; byte verification decodes no columns."""
    G.require(permit);verify();x=json.loads((G.DOC/'SOURCE_COVERAGE.json').read_text())
    sha=__import__('hashlib').sha256()
    with open(x['source_path'],'rb') as stream:
        while True:
            chunk=stream.read(1024*1024)
            if not chunk:break
            sha.update(chunk)
    if sha.hexdigest()!=x['source_file_sha256']:raise Stop('STOP_CANONICAL_SOURCE_BYTES_CHANGED')

"""Synthetic root/review/git bindings, with all network unavailable."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib,json
from . import admission as A
from .contract import HERE,PLAN_SHA,SCOPE,GateError,NetworkNotAdmitted,code_digest
from .transport import HTTPTransport

def denied(fn):
    try:fn()
    except GateError:return
    raise AssertionError('network guard accepted invalid grant')

def run():
    denied(lambda:HTTPTransport(None))
    with TemporaryDirectory(dir=HERE) as tmp:
        t=Path(tmp);review=t/'review.json';grant=t/'grant.json'
        old=A.REVIEW;A.REVIEW=review
        try:
            digest=code_digest()
            review_data=dict(passed=True,collector_preparation_passed=True,
                network_collection_authorized=False,source_model_admission=False,predictor_admission=False,code_digest=digest,request_plan_sha256=PLAN_SHA)
            review.write_text(json.dumps(review_data))
            good=dict(scope=SCOPE,network_admission=True,source_model_admission=False,
                predictor_admission=False,request_plan_sha256=PLAN_SHA,code_digest=digest,
                root_commit='1'*40,review_sha256=hashlib.sha256(review.read_bytes()).hexdigest())
            def check(data,reader=None,contains=None):
                grant.write_text(json.dumps(data))
                return A.authorize(grant,reader=reader or (lambda path,commit:(A.REPO/path).read_bytes()),
                    head='2'*40,contains=contains or (lambda commit,head:True))
            assert check(good)==good
            for field,value in [('scope','OTHER'),('network_admission',False),('network_admission',1),
                ('source_model_admission',True),('predictor_admission',True),
                ('request_plan_sha256','bad'),('code_digest','bad'),('review_sha256','bad'),
                ('root_commit','bad')]:
                denied(lambda field=field,value=value:check({**good,field:value}))
            denied(lambda:check(good,reader=lambda path,commit:b'not-committed-bytes'))
            denied(lambda:check(good,contains=lambda commit,head:False))
            review.write_text(json.dumps({**review_data,'collector_preparation_passed':False}))
            altered={**good,'review_sha256':hashlib.sha256(review.read_bytes()).hexdigest()}
            denied(lambda:check(altered))
        finally:A.REVIEW=old
    return dict(missing_grant_denied=True,binding_mutations=12,network_calls=0,
                ancestor_commit_allowed_only_with_exact_unchanged_sources=True)

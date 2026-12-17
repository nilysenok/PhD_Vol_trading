"""Independent fake-grant/git bindings. All positive fixtures are metadata only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import hashlib,json
from ..source_alfred_vix_dense import contract as C
from ..source_alfred_vix_recovery import contract as R,admission as A
from ..source_alfred_vix_recovery.transport import HTTPTransport
from ..source_alfred_vix_recovery.snapshot import load_plan,HERE
from .pure import denied
OUT=Path(__file__).resolve().parent


def run():
    denied(lambda:HTTPTransport(None))
    plan=load_plan()
    with TemporaryDirectory(dir=OUT) as tmp:
        t=Path(tmp);review=t/'review.json';grant=t/'grant.json'
        d=dict(passed=True,recovery_preparation_passed=True,network_collection_authorized=False,
            source_model_admission=False,predictor_admission=False,code_digest=R.code_digest(),
            recovery_plan_sha256=R.plan_sha(),old_seal_sha256=plan['old_seal_sha256'],
            original_failure_result_sha256=plan['original_failure_result_sha256'])
        review.write_text(json.dumps(d))
        a=dict(scope=R.SCOPE,network_admission=True,source_model_admission=False,predictor_admission=False,
            original_request_plan_sha256=C.PLAN_SHA,recovery_plan_sha256=R.plan_sha(),old_seal_sha256=plan['old_seal_sha256'],
            original_failure_result_sha256=plan['original_failure_result_sha256'],controlled_retry_key=plan['controlled_retry_key'],
            max_new_network_attempts=1933,max_total_network_attempts=2303,code_digest=R.code_digest(),
            review_sha256=hashlib.sha256(review.read_bytes()).hexdigest(),root_commit='1'*40)
        with patch.object(A,'REVIEW',review),patch.object(A,'load_plan',return_value=plan):
            paths=[HERE/n for n in R.code_seal()]+[C.HERE/n for n in C.code_seal()]
            paths += [HERE/'RECOVERY_PLAN.json',HERE/'OLD_SEAL.json',C.METHOD/'DENSE_REQUESTS.csv',C.METHOD/'DENSE_ORIGINS.csv',review]
            def call(data,bad=None,ancestor=True):
                grant.write_text(json.dumps(data))
                return A.authorize(grant,reader=lambda relative,commit:b'CHANGED' if A.REPO/relative==bad else (A.REPO/relative).read_bytes(),
                    head='2'*40,contains=lambda commit,head:ancestor)
            assert call(a)==a
            for p in paths:denied(lambda p=p:call(a,bad=p))
            mutations=[('network_admission',False),('network_admission',1),('source_model_admission',True),
                ('predictor_admission',True),('max_new_network_attempts',1934),('max_total_network_attempts',2304),
                ('controlled_retry_key','OTHER'),('old_seal_sha256','bad'),('original_failure_result_sha256','bad'),
                ('recovery_plan_sha256','bad'),('original_request_plan_sha256','bad'),('scope','OTHER'),
                ('code_digest','bad'),('review_sha256','bad'),('root_commit','bad')]
            for k,v in mutations:denied(lambda k=k,v=v:call({**a,k:v}))
            denied(lambda:call(a,ancestor=False))
    return dict(passed=True,sealed_path_mutations=len(paths),grant_mutations=len(mutations)+1,
        no_grant_denied=True,positive_fixture_metadata_only=True)

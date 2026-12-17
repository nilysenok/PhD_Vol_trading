"""Independent fake-git probe grants; real HTTP remains prohibited."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json
from ..source_alfred_bulk_civil_probe import admission as A
from ..source_alfred_bulk_civil_probe.transport import HTTPTransport
from .pure import denied
HERE=Path(__file__).resolve().parent


def run():
    with patch.object(Path,'read_bytes',side_effect=AssertionError('before grant')):denied(lambda:HTTPTransport(None))
    with TemporaryDirectory(dir=HERE) as tmp:
        t=Path(tmp);review=t/'review.json';grant=t/'grant.json'
        review.write_text(json.dumps(dict(passed=True,preparation_only=True,network_collection_authorized=False,code_digest=A.code_digest())))
        with patch.object(A,'REVIEW',review):
            good=dict(scope='SIX_KEY_SOLO_SOURCE_DIAGNOSIS_ONLY',network_collection_authorized=True,
                source_model_admission=False,predictor_admission=False,code_digest=A.code_digest(),
                review_sha256=A.sha(review),bank_snapshot_sha256=A.sha(A.BANK),diagnosis_sha256=A.sha(A.DIAG),
                maximum_requests=12,maximum_body_bytes=96012,workers=2,timeout_seconds=30,automatic_retry=False,
                extended_metadata_diagnostic=False,root_commit='1'*40)
            paths=A.paths()+[A.HERE/'PLAN.md',review,A.BANK,A.DIAG]
            def call(data,bad=None,ancestor=True):
                grant.write_text(json.dumps(data))
                def git(args,**kwargs):
                    if args[1]=='merge-base':return SimpleNamespace(returncode=0 if ancestor else 1)
                    p=A.REPO/args[2].split(':',1)[1]
                    return SimpleNamespace(returncode=0,stdout=b'CHANGED' if p==bad else p.read_bytes())
                with patch('subprocess.run',git):return A.authorize(grant)
            assert call(good)==good
            assert call({**good,'extended_metadata_diagnostic':True})['extended_metadata_diagnostic'] is True
            for p in paths:denied(lambda p=p:call(good,bad=p))
            tests=[('scope','WRONG'),('network_collection_authorized',False),('network_collection_authorized',1),
                ('source_model_admission',True),('predictor_admission',True),('code_digest','bad'),('review_sha256','bad'),
                ('bank_snapshot_sha256','bad'),('diagnosis_sha256','bad'),('maximum_requests',13),('maximum_body_bytes',96013),
                ('workers',3),('timeout_seconds',31),('automatic_retry',True),('extended_metadata_diagnostic',1),('root_commit','bad')]
            for k,v in tests:denied(lambda k=k,v=v:call({**good,k:v}))
            denied(lambda:call(good,ancestor=False))
    return dict(passed=True,sealed_path_mutations=len(paths),grant_mutations=len(tests)+1,
        no_grant_before_HTTP=True,optional_extended_flag_explicit_boolean=True,positive_case_metadata_only=True)

"""Independent fake-git finite-certificate grants; actual source values closed."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json
from ..source_alfred_bulk_finite import admission as A,runner as R
from ..source_alfred_bulk_parity.metadata import ParityStop
from .pure import denied
HERE=Path(__file__).resolve().parent


def run():
    with patch.object(Path,'read_bytes',side_effect=AssertionError('payload closed')):denied(lambda:R.run(None))
    with TemporaryDirectory(dir=HERE) as tmp:
        t=Path(tmp);review=t/'review.json';grant=t/'grant.json'
        d=dict(passed=True,preparation_only=True,actual_numeric_admission=False,code_digest=A.code_digest())
        review.write_text(json.dumps(d))
        with patch.object(A,'REVIEW',review):
            good=dict(scope=A.SCOPE,offline_numeric_certificate_admission=True,source_model_admission=False,
                predictor_admission=False,code_digest=A.code_digest(),zip_sha256=A.P.ZIP_SHA,
                reference_bindings_sha256=A.P.sha(A.P.BINDINGS),primary_schema_sha256=A.P.sha(A.P.SCHEMA),
                schema_review_sha256=A.P.sha(A.P.SCHEMA_REVIEW),finite_review_sha256=A.P.sha(review),
                original_strict_result_sha256=A.P.sha(A.ORIGINAL),root_commit='1'*40)
            paths=A.sealed_paths()
            def call(data,bad=None,ancestor=True):
                grant.write_text(json.dumps(data))
                def git(args,**kwargs):
                    if args[1]=='merge-base':return SimpleNamespace(returncode=0 if ancestor else 1)
                    relative=args[2].split(':',1)[1];p=A.P.REPO/relative
                    return SimpleNamespace(returncode=0,stdout=b'CHANGED' if p==bad else p.read_bytes())
                with patch('subprocess.run',git):return A.authorize(grant)
            assert call(good)==good
            for p in paths:denied(lambda p=p:call(good,bad=p))
            tests=[('scope','OTHER'),('offline_numeric_certificate_admission',False),('offline_numeric_certificate_admission',1),
                ('source_model_admission',True),('predictor_admission',True),('zip_sha256','bad'),('code_digest','bad'),
                ('reference_bindings_sha256','bad'),('primary_schema_sha256','bad'),('schema_review_sha256','bad'),
                ('finite_review_sha256','bad'),('original_strict_result_sha256','bad'),('root_commit','bad')]
            for k,v in tests:denied(lambda k=k,v=v:call({**good,k:v}))
            denied(lambda:call(good,ancestor=False))
    original=Path.exists
    def exists(p):return True if p==A.HERE/'ACTUAL_FINITE_CERTIFICATE.json' else original(p)
    with patch.object(A,'authorize',return_value={}),patch.object(Path,'exists',exists),patch.object(Path,'read_bytes',side_effect=AssertionError('body before no-overwrite gate')):
        denied(lambda:R.run('metadata-only-fixture'))
    return dict(passed=True,no_grant_before_bodies=True,no_overwrite_before_bodies=True,
        sealed_path_mutations=len(paths),grant_mutations=len(tests)+1,positive_case_metadata_only=True)

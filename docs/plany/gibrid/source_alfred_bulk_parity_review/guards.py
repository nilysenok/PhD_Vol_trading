"""Independent fake-grant/git tests; never grants actual source numeric access."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import hashlib,json
from ..source_alfred_bulk_parity import admission as A,runner as R
from ..source_alfred_bulk_parity.metadata import ParityStop
HERE=Path(__file__).resolve().parent


def denied(fn):
    try:fn()
    except ParityStop:return
    raise AssertionError('unsafe actual numeric admission')


def run():
    with patch.object(Path,'read_bytes',side_effect=AssertionError('payload closed')):denied(lambda:R.run(None))
    with TemporaryDirectory(dir=HERE) as tmp:
        t=Path(tmp);review=t/'review.json';grant=t/'grant.json'
        d=dict(passed=True,preparation_only=True,actual_numeric_parity_admission=False,code_digest=A.code_digest())
        review.write_text(json.dumps(d))
        with patch.object(A,'REVIEW',review):
            good=dict(scope=A.SCOPE,offline_numeric_parity_admission=True,source_model_admission=False,
                predictor_admission=False,code_digest=A.code_digest(),zip_sha256=A.ZIP_SHA,
                reference_bindings_sha256=A.sha(A.BINDINGS),primary_schema_sha256=A.sha(A.SCHEMA),
                schema_review_sha256=A.sha(A.SCHEMA_REVIEW),parity_review_sha256=A.sha(review),root_commit='1'*40)
            paths=A.sealed_paths()
            def call(data,bad=None,ancestor=True):
                grant.write_text(json.dumps(data))
                def git(args,**kwargs):
                    if args[1]=='merge-base':return SimpleNamespace(returncode=0 if ancestor else 1)
                    relative=args[2].split(':',1)[1];p=A.REPO/relative
                    return SimpleNamespace(returncode=0,stdout=b'CHANGED' if p==bad else p.read_bytes())
                with patch('subprocess.run',git):return A.authorize(grant)
            assert call(good)==good  # only metadata, no runner/CSV decoding
            for p in paths:denied(lambda p=p:call(good,bad=p))
            tests=[('scope','OTHER'),('offline_numeric_parity_admission',False),('offline_numeric_parity_admission',1),
                ('source_model_admission',True),('predictor_admission',True),('zip_sha256','bad'),('code_digest','bad'),
                ('reference_bindings_sha256','bad'),('primary_schema_sha256','bad'),('schema_review_sha256','bad'),
                ('parity_review_sha256','bad'),('root_commit','bad')]
            for k,v in tests:denied(lambda k=k,v=v:call({**good,k:v}))
            denied(lambda:call(good,ancestor=False))
    # Existing immutable result must stop before any actual observation body read.
    original=Path.exists
    def exists(p):return True if p==A.HERE/'ACTUAL_PARITY_RESULT.json' else original(p)
    with patch.object(A,'authorize',return_value={}),patch.object(Path,'exists',exists),patch.object(Path,'read_bytes',side_effect=AssertionError('body before no-overwrite gate')):
        denied(lambda:R.run('metadata-only-fixture'))
    return dict(passed=True,no_grant_before_bodies=True,existing_result_before_bodies=True,
        sealed_path_mutations=len(paths),grant_mutations=len(tests)+1,positive_case_metadata_only=True)

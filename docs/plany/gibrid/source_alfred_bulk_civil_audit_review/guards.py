"""Independent fake-git source-audit permissions; actual numeric bodies closed."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json
from ..source_alfred_bulk_civil_audit import admission as A,runner as R
from ..source_alfred_bulk_civil_audit.snapshot import sha
from .pure import denied
HERE=Path(__file__).resolve().parent


def run():
    with patch.object(Path,'read_bytes',side_effect=AssertionError('body before grant')):denied(lambda:R.run(None))
    bank=A.HERE/'BANK_CHECKPOINT_REVIEWED.json';v2=A.HERE/'V2_CHECKPOINT_LOCAL.json'
    b=json.loads(bank.read_text());v=json.loads(v2.read_text())
    marker=A.REPO/v['checkpoint']
    metadata=[A.REPO/b[k] for k in ('independent_metadata_review','independent_metadata_report')]
    plans=[A.BASE/'source_alfred_bulk_civil_plan'/x for x in ('manifest.json','BATCHES.csv','KEYS.csv','ORIGINS.csv')]
    with TemporaryDirectory(dir=HERE) as tmp:
        t=Path(tmp);review=t/'review.json';grant=t/'grant.json'
        review.write_text(json.dumps(dict(passed=True,preparation_only=True,actual_numeric_admission=False,code_digest=A.code_digest())))
        with patch.object(A,'REVIEW',review):
            good=dict(scope=A.SCOPE,offline_source_numeric_audit=True,source_model_admission=False,predictor_admission=False,
                code_digest=A.code_digest(),review_sha256=sha(review),root_commit='1'*40,
                bank_snapshot=str(bank.relative_to(A.REPO)),bank_snapshot_sha256=sha(bank),
                v2_snapshot=str(v2.relative_to(A.REPO)),v2_snapshot_sha256=sha(v2))
            paths=A.code_paths()+[bank,v2]+plans+[marker]+metadata+[A.HERE/'PLAN.md',review,A.BASE/'source_alfred_vix_method/DENSE_REQUESTS.csv']
            def call(data,bad=None,ancestor=True):
                grant.write_text(json.dumps(data))
                def git(args,**kwargs):
                    if args[1]=='merge-base':return SimpleNamespace(returncode=0 if ancestor else 1)
                    p=A.REPO/args[2].split(':',1)[1]
                    return SimpleNamespace(returncode=0,stdout=b'CHANGED' if p==bad else p.read_bytes())
                with patch('subprocess.run',git):return A.authorize(grant)
            assert call(good)[0]==good
            for p in paths:denied(lambda p=p:call(good,bad=p))
            tests=[('scope','WRONG'),('offline_source_numeric_audit',False),('offline_source_numeric_audit',1),
                ('source_model_admission',True),('predictor_admission',True),('code_digest','bad'),('review_sha256','bad'),
                ('bank_snapshot_sha256','bad'),('v2_snapshot_sha256','bad'),('root_commit','bad'),
                ('bank_snapshot','/tmp/not_allowed.json')]
            for k,val in tests:denied(lambda k=k,val=val:call({**good,k:val}))
            denied(lambda:call(good,ancestor=False))
    original=Path.exists
    def exists(p):return True if p==A.HERE/'ACTUAL_SOURCE_AUDIT.json' else original(p)
    with patch.object(A,'authorize',return_value=({},[])),patch.object(Path,'exists',exists),\
        patch.object(Path,'read_bytes',side_effect=AssertionError('body before output-preservation gate')):
        denied(lambda:R.run('fake'))
    return dict(passed=True,sealed_path_mutations=len(paths),grant_mutations=len(tests)+1,
        no_grant_before_bodies=True,no_overwrite_before_bodies=True,positive_case_metadata_only=True)


if __name__=='__main__':print(run())

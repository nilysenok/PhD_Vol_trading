"""Independent fake-git diagnostic-only grants, no actual quote parsing."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json
from ..source_alfred_bulk_civil_forensic_v2 import admission as A,runner as R
from ..source_alfred_bulk_civil_audit_review.pure import denied
HERE=Path(__file__).resolve().parent


def run():
    with patch.object(Path,'read_bytes',side_effect=AssertionError('before root grant')):denied(lambda:R.run(None))
    bank=json.loads(A.BANK.read_text());v2=json.loads(A.V2.read_text())
    marker=A.REPO/v2['checkpoint'];extra=[A.REPO/bank[k] for k in ('independent_metadata_review','independent_metadata_report')]
    plans=[A.BASE/'source_alfred_bulk_civil_plan'/x for x in ('manifest.json','BATCHES.csv','KEYS.csv','ORIGINS.csv')]
    with TemporaryDirectory(dir=HERE) as tmp:
        t=Path(tmp);review=t/'review.json';grant=t/'grant.json'
        review.write_text(json.dumps(dict(passed=True,preparation_only=True,actual_numeric_authorized=False,code_digest=A.code_digest())))
        with patch.object(A,'REVIEW',review):
            good=dict(scope='FORENSIC_ALL990_MISMATCH_DIAGNOSTIC_V2_ONLY',offline_numeric_forensic_authorized=True,
                source_model_admission=False,predictor_admission=False,code_digest=A.code_digest(),review_sha256=A.sha(review),
                bank_snapshot_sha256=A.sha(A.BANK),v2_snapshot_sha256=A.sha(A.V2),original_stop_sha256=A.sha(A.STOP),
                future_diagnosis_sha256=A.sha(A.DIAG),raw_support_diagnosis_sha256=A.sha(A.RAW),
                prior_forensic_grant_sha256=A.sha(A.PRIOR/'ROOT_FORENSIC_GRANT.json'),
                prior_forensic_stderr_sha256=A.sha(A.PRIOR/'ACTUAL_RUN.stderr.log'),
                prior_forensic_stdout_sha256=A.sha(A.PRIOR/'ACTUAL_RUN.stdout.log'),root_commit='1'*40)
            failed=[A.PRIOR/x for x in ('ROOT_FORENSIC_GRANT.json','ACTUAL_RUN.stderr.log','ACTUAL_RUN.stdout.log')]
            paths=A.paths()+[A.HERE/'PLAN.md',review,A.BANK,A.V2,A.STOP,A.DIAG,marker,A.RAW]+extra+plans+failed
            def call(data,bad=None,ancestor=True):
                grant.write_text(json.dumps(data))
                def git(args,**kwargs):
                    if args[1]=='merge-base':return SimpleNamespace(returncode=0 if ancestor else 1)
                    p=A.REPO/args[2].split(':',1)[1]
                    return SimpleNamespace(returncode=0,stdout=b'CHANGED' if p==bad else p.read_bytes())
                with patch('subprocess.run',git):return A.authorize(grant)
            assert call(good)==good
            for p in paths:denied(lambda p=p:call(good,bad=p))
            tests=[('scope','WRONG'),('offline_numeric_forensic_authorized',False),('offline_numeric_forensic_authorized',1),
                ('source_model_admission',True),('predictor_admission',True),('code_digest','bad'),('review_sha256','bad'),
                ('bank_snapshot_sha256','bad'),('v2_snapshot_sha256','bad'),('original_stop_sha256','bad'),
                ('future_diagnosis_sha256','bad'),('raw_support_diagnosis_sha256','bad'),
                ('prior_forensic_grant_sha256','bad'),('prior_forensic_stderr_sha256','bad'),('prior_forensic_stdout_sha256','bad'),('root_commit','bad')]
            for k,v in tests:denied(lambda k=k,v=v:call({**good,k:v}))
            denied(lambda:call(good,ancestor=False))
    original=Path.exists
    def exists(p):return True if p==A.HERE/'ACTUAL_ALL990_DIAGNOSTIC.json' else original(p)
    with patch.object(A,'authorize',return_value={}),patch.object(Path,'exists',exists),\
        patch.object(Path,'read_bytes',side_effect=AssertionError('before outcome preservation')):
        denied(lambda:R.run('fake'))
    return dict(passed=True,sealed_path_mutations=len(paths),grant_mutations=len(tests)+1,
        no_grant_before_bodies=True,no_overwrite_before_bodies=True,positive_case_metadata_only=True)

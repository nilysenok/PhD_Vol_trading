"""Separate forensic offline grant, never inferred source-model authority."""
from pathlib import Path
from hashlib import sha256
import json,re,subprocess
from ..source_alfred_bulk_civil_audit.snapshot import BASE,REPO,sha
from ..source_alfred_bulk_parity.metadata import need
HERE=Path(__file__).resolve().parent
REVIEW=BASE/'source_alfred_bulk_civil_forensic_v2_review/validation.json'
BANK=BASE/'source_alfred_bulk_civil_audit/BANK_CHECKPOINT_REVIEWED.json'
V2=BASE/'source_alfred_bulk_civil_audit/V2_CHECKPOINT_LOCAL.json'
STOP=BASE/'source_alfred_bulk_civil_audit/STOP_BEFORE_DECIMAL.json'
DIAG=BASE/'source_alfred_bulk_civil_diag/FUTURE_CELLS.json'
PRIOR=BASE/'source_alfred_bulk_civil_forensic'
RAW=BASE/'source_alfred_bulk_civil_diag/ALL990_RAW_PREFIX.json'

def paths():
    return sorted(list(HERE.glob('*.py'))+list((BASE/'source_alfred_bulk_civil_audit').glob('*.py'))+
        [PRIOR/'reader.py']+[BASE/'source_alfred_bulk_parity'/x for x in ('metadata.py','parity.py')])
def code_digest():return sha256(json.dumps({str(p.relative_to(BASE)):sha(p) for p in paths()},sort_keys=True).encode()).hexdigest()
def authorize(path):
    need(path is not None and Path(path).exists(),'explicit forensic root grant required')
    g=json.loads(Path(path).read_text());expected=dict(scope='FORENSIC_ALL990_MISMATCH_DIAGNOSTIC_V2_ONLY',
        offline_numeric_forensic_authorized=True,source_model_admission=False,predictor_admission=False,
        code_digest=code_digest(),review_sha256=sha(REVIEW),bank_snapshot_sha256=sha(BANK),v2_snapshot_sha256=sha(V2),
        original_stop_sha256=sha(STOP),future_diagnosis_sha256=sha(DIAG),raw_support_diagnosis_sha256=sha(RAW),
        prior_forensic_grant_sha256=sha(PRIOR/'ROOT_FORENSIC_GRANT.json'),prior_forensic_stderr_sha256=sha(PRIOR/'ACTUAL_RUN.stderr.log'),
        prior_forensic_stdout_sha256=sha(PRIOR/'ACTUAL_RUN.stdout.log'))
    for k,v in expected.items():need(type(g.get(k)) is type(v) and g[k]==v,'forensic grant '+k)
    c=g.get('root_commit');need(isinstance(c,str) and re.fullmatch('[a-f0-9]{40}',c) is not None,'root_commit')
    args=dict(cwd=REPO,capture_output=True)
    need(subprocess.run(['git','merge-base','--is-ancestor',c,'HEAD'],**args).returncode==0,'rootcommit ancestor')
    bank=json.loads(BANK.read_text());v2=json.loads(V2.read_text())
    marker=(REPO/v2['checkpoint']).resolve();need(marker.is_relative_to(BASE/'source_alfred_bulk_civil_audit'),'immutable local marker')
    extra=[REPO/bank[k] for k in ('independent_metadata_review','independent_metadata_report')]
    plans=[BASE/'source_alfred_bulk_civil_plan'/x for x in ('manifest.json','BATCHES.csv','KEYS.csv','ORIGINS.csv')]
    failed=[PRIOR/x for x in ('ROOT_FORENSIC_GRANT.json','ACTUAL_RUN.stderr.log','ACTUAL_RUN.stdout.log')]
    for p in paths()+[HERE/'PLAN.md',REVIEW,BANK,V2,STOP,DIAG,marker,RAW]+extra+plans+failed:
        r=subprocess.run(['git','show',c+':'+p.relative_to(REPO).as_posix()],**args)
        need(r.returncode==0 and r.stdout==p.read_bytes(),'sealed forensic input drift')
    review=json.loads(REVIEW.read_text());stop=json.loads(STOP.read_text())
    need(review.get('passed') is True and review.get('preparation_only') is True and review.get('code_digest')==code_digest(),'independent forensic preparation')
    need(review.get('actual_numeric_authorized') is False,'review not runtime grant')
    need(stop.get('passed') is False and stop.get('numeric_conversion_phase_reached') is False,'original failed criterion retained')
    return g

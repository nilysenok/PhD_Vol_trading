"""Exact separate bounded root grant; never inferred from previous grants."""
from pathlib import Path
from hashlib import sha256
import json,re,subprocess
from ..source_alfred_bulk_parity.metadata import need
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;REPO=BASE.parents[2]
REVIEW=BASE/'source_alfred_bulk_civil_probe_review/validation.json'
BANK=BASE/'source_alfred_bulk_civil_audit/BANK_CHECKPOINT_REVIEWED.json'
DIAG=BASE/'source_alfred_bulk_civil_diag/FUTURE_CELLS.json'
REASON=BASE/'source_alfred_vix_recovery/reason.py'

def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def paths():return sorted(list(HERE.glob('*.py'))+[REASON,BASE/'source_alfred_bulk_parity/metadata.py'])
def code_digest():return sha256(json.dumps({str(p.relative_to(BASE)):sha(p) for p in paths()},sort_keys=True).encode()).hexdigest()
def authorize(path):
    need(path is not None and Path(path).exists(),'explicit six-key probe root grant required')
    g=json.loads(Path(path).read_text());expected=dict(scope='SIX_KEY_SOLO_SOURCE_DIAGNOSIS_ONLY',
        network_collection_authorized=True,source_model_admission=False,predictor_admission=False,
        code_digest=code_digest(),review_sha256=sha(REVIEW),bank_snapshot_sha256=sha(BANK),diagnosis_sha256=sha(DIAG),
        maximum_requests=12,maximum_body_bytes=96012,workers=2,timeout_seconds=30,automatic_retry=False)
    for k,v in expected.items():need(type(g.get(k)) is type(v) and g[k]==v,'probe grant '+k)
    need(type(g.get('extended_metadata_diagnostic')) is bool,'explicit extended phase flag')
    c=g.get('root_commit');need(isinstance(c,str) and re.fullmatch('[a-f0-9]{40}',c) is not None,'root_commit')
    args=dict(cwd=REPO,capture_output=True)
    need(subprocess.run(['git','merge-base','--is-ancestor',c,'HEAD'],**args).returncode==0,'rootcommit ancestor')
    for p in paths()+[HERE/'PLAN.md',REVIEW,BANK,DIAG]:
        r=subprocess.run(['git','show',c+':'+p.relative_to(REPO).as_posix()],**args)
        need(r.returncode==0 and r.stdout==p.read_bytes(),'sealed input/code drift')
    review=json.loads(REVIEW.read_text())
    need(review.get('passed') is True and review.get('preparation_only') is True and review.get('code_digest')==code_digest(),'independent probe preparation')
    need(review.get('network_collection_authorized') is False,'review is not runtime grant')
    return g

"""Separate root grant for a finite-only certificate, never strict parity PASS."""
from pathlib import Path
from hashlib import sha256
import json,re,subprocess
from ..source_alfred_bulk_parity import admission as P
from ..source_alfred_bulk_parity.metadata import need
HERE=Path(__file__).resolve().parent
REVIEW=HERE.parent/'source_alfred_bulk_finite_review/validation.json'
ORIGINAL=P.HERE/'ACTUAL_PARITY_RESULT.json'
SCOPE='VIXCLS_FINITE_STATE_EQUIVALENCE_OFFLINE_ONLY'

def code_digest():
    paths=sorted(list(HERE.glob('*.py'))+list(P.HERE.glob('*.py')))
    files={str(p.relative_to(HERE.parent)):P.sha(p) for p in paths}
    return sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()

def sealed_paths():
    return P.sealed_paths()+sorted(HERE.glob('*.py'))+[HERE/'PLAN.md',REVIEW,ORIGINAL]

def authorize(path):
    need(path is not None and Path(path).exists(),'No explicit finite-certificate root grant')
    grant=json.loads(Path(path).read_text())
    expected=dict(scope=SCOPE,offline_numeric_certificate_admission=True,
        source_model_admission=False,predictor_admission=False,code_digest=code_digest(),
        zip_sha256=P.ZIP_SHA,reference_bindings_sha256=P.sha(P.BINDINGS),
        primary_schema_sha256=P.sha(P.SCHEMA),schema_review_sha256=P.sha(P.SCHEMA_REVIEW),
        finite_review_sha256=P.sha(REVIEW),original_strict_result_sha256=P.sha(ORIGINAL))
    for key,value in expected.items():
        need(type(grant.get(key)) is type(value) and grant.get(key)==value,'finite grant binding: '+key)
    commit=grant.get('root_commit')
    need(isinstance(commit,str) and re.fullmatch(r'[0-9a-f]{40}',commit) is not None,'root_commit required')
    args=dict(cwd=P.REPO,capture_output=True)
    need(subprocess.run(['git','merge-base','--is-ancestor',commit,'HEAD'],**args).returncode==0,'root_commit not ancestor')
    for file in sealed_paths():
        relative=file.relative_to(P.REPO).as_posix()
        result=subprocess.run(['git','show',commit+':'+relative],**args)
        need(result.returncode==0 and result.stdout==file.read_bytes(),'uncommitted/drifted sealed input: '+relative)
    review=json.loads(REVIEW.read_text());original=json.loads(ORIGINAL.read_text())
    need(review.get('passed') is True and review.get('preparation_only') is True,'finite independent preparation')
    need(review.get('actual_numeric_admission') is False and review.get('code_digest')==code_digest(),'finite review scope/code')
    need(original.get('passed') is False and original.get('numeric_decimal_calls')==0,'original strict FALSE retained')
    return grant

"""Separate offline VXV finite-certificate authorization; no model/network grant."""
from pathlib import Path
from hashlib import sha256
import json,re,subprocess
from ..source_alfred_bulk_parity import admission as P
from ..source_alfred_bulk_parity.metadata import need
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
REVIEW=BASE/'source_alfred_bulk_vxv_finite_review/validation.json'
METADATA=BASE/'source_alfred_bulk_vxv_resume/resume_metadata.json'
METADATA_REVIEW=BASE/'source_alfred_bulk_vxv_resume_review/validation.json'
BINDINGS=BASE/'source_alfred_bulk_vxv_pilot/reference_bindings.json'
ZIP=BASE/'source_alfred_bulk_vxv_resume/local_raw/2.body'
ZIP_SHA='83926c51f4721a8456b995340cc7abe12624c32e9a670571881341624ef34a0e'
SCOPE='VXVCLS_FINITE_STATE_EQUIVALENCE_OFFLINE_ONLY'

def dependency_paths():
    return [P.HERE/x for x in ('metadata.py','parity.py','admission.py')]+[BASE/'source_alfred_bulk_finite'/x for x in ('finite.py','state.py')]

def code_digest():
    paths=sorted(list(HERE.glob('*.py'))+dependency_paths())
    files={str(p.relative_to(BASE)):P.sha(p) for p in paths}
    return sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()

def sealed_paths():
    return sorted(list(HERE.glob('*.py'))+dependency_paths()+[HERE/'PLAN.md',REVIEW,METADATA,METADATA_REVIEW,BINDINGS])

def authorize(path):
    need(path is not None and Path(path).exists(),'No explicit VXV finite-certificate root grant')
    grant=json.loads(Path(path).read_text())
    expected=dict(scope=SCOPE,offline_numeric_certificate_admission=True,
        source_model_admission=False,predictor_admission=False,code_digest=code_digest(),
        zip_sha256=ZIP_SHA,reference_bindings_sha256=P.sha(BINDINGS),
        metadata_sha256=P.sha(METADATA),metadata_review_sha256=P.sha(METADATA_REVIEW),
        finite_review_sha256=P.sha(REVIEW))
    for key,value in expected.items():
        need(type(grant.get(key)) is type(value) and grant.get(key)==value,'VXV finite grant binding: '+key)
    commit=grant.get('root_commit')
    need(isinstance(commit,str) and re.fullmatch(r'[0-9a-f]{40}',commit) is not None,'root_commit required')
    args=dict(cwd=P.REPO,capture_output=True)
    need(subprocess.run(['git','merge-base','--is-ancestor',commit,'HEAD'],**args).returncode==0,'root_commit not ancestor')
    for file in sealed_paths():
        relative=file.relative_to(P.REPO).as_posix()
        result=subprocess.run(['git','show',commit+':'+relative],**args)
        need(result.returncode==0 and result.stdout==file.read_bytes(),'uncommitted/drifted sealed input: '+relative)
    review=json.loads(REVIEW.read_text());metadata_review=json.loads(METADATA_REVIEW.read_text())
    need(review.get('passed') is True and review.get('preparation_only') is True,'VXV finite independent preparation')
    need(review.get('actual_numeric_admission') is False and review.get('code_digest')==code_digest(),'VXV finite review scope/code')
    need(metadata_review.get('passed') is True and metadata_review.get('numeric_values_parsed') is False,'VXV metadata preparation')
    return grant

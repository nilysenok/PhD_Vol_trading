"""Separate post-review/root-commit network grant for the exact recovery schedule."""
from pathlib import Path
import hashlib,json,subprocess,re
from ..source_alfred_vix_dense import contract as C
from ..source_alfred_vix_dense.admission import git_bytes,ancestor,REPO
from . import contract as R
from .snapshot import load_plan,HERE,sha
REVIEW=HERE.parent/'source_alfred_vix_recovery_review/validation.json'

def authorize(path,reader=git_bytes,head=None,contains=ancestor):
    if path is None or not Path(path).exists():raise C.NetworkNotAdmitted('No V2 root network grant')
    a=json.loads(Path(path).read_text());plan=load_plan()
    required=dict(scope=R.SCOPE,network_admission=True,source_model_admission=False,predictor_admission=False,
        original_request_plan_sha256=C.PLAN_SHA,recovery_plan_sha256=R.plan_sha(),
        old_seal_sha256=plan['old_seal_sha256'],original_failure_result_sha256=plan['original_failure_result_sha256'],
        controlled_retry_key=plan['controlled_retry_key'],max_new_network_attempts=1933,
        max_total_network_attempts=2303,code_digest=R.code_digest())
    for k,v in required.items():C.require(type(a.get(k)) is type(v) and a.get(k)==v,'V2 grant binding: '+k)
    C.require(REVIEW.exists(),'missing V2 review')
    rb=REVIEW.read_bytes();review=json.loads(rb)
    C.require(hashlib.sha256(rb).hexdigest()==a.get('review_sha256'),'V2 review SHA')
    for k in ('passed','recovery_preparation_passed'):C.require(review.get(k) is True,'V2 review '+k)
    for k in ('network_collection_authorized','source_model_admission','predictor_admission'):
        C.require(review.get(k) is False,'V2 review scope '+k)
    C.require(review.get('old_seal_sha256')==plan['old_seal_sha256'],'V2 review/old seal')
    C.require(review.get('original_failure_result_sha256')==plan['original_failure_result_sha256'],'V2 review/failure')
    C.require(review.get('code_digest')==R.code_digest() and review.get('recovery_plan_sha256')==R.plan_sha(),'V2 review/code/plan')
    current=head or subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    commit=a.get('root_commit','');C.require(re.fullmatch('[a-f0-9]{40}',commit) is not None,'root commit SHA')
    C.require(contains(commit,current),'root freeze not in HEAD history')
    paths=[HERE/n for n in R.code_seal()]+[C.HERE/n for n in C.code_seal()]
    paths += [HERE/'RECOVERY_PLAN.json',HERE/'OLD_SEAL.json',C.METHOD/'DENSE_REQUESTS.csv',C.METHOD/'DENSE_ORIGINS.csv',REVIEW]
    for p in paths:C.require(reader(str(p.relative_to(REPO)),commit)==p.read_bytes(),'uncommitted V2 binding: '+p.name)
    return a

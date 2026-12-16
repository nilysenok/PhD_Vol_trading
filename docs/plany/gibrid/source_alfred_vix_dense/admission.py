"""A preparation review never authorizes HTTP; root must grant it after commit."""
from pathlib import Path
import hashlib,json,subprocess,re
from .contract import HERE,METHOD,PLAN_SHA,SCOPE,NetworkNotAdmitted,code_digest,code_seal,require
REPO=HERE.parents[3]
REVIEW=HERE.parent/'source_alfred_vix_dense_review/validation.json'

def git_bytes(relative,commit):
    return subprocess.check_output(['git','show',commit+':'+relative],cwd=REPO,stderr=subprocess.DEVNULL)

def ancestor(commit,head):
    return subprocess.run(['git','merge-base','--is-ancestor',commit,head],cwd=REPO).returncode==0

def authorize(path,reader=git_bytes,head=None,contains=ancestor):
    if path is None or not Path(path).exists():raise NetworkNotAdmitted('No separate root network admission')
    a=json.loads(Path(path).read_text())
    required=dict(scope=SCOPE,network_admission=True,source_model_admission=False,
                  predictor_admission=False,request_plan_sha256=PLAN_SHA,code_digest=code_digest())
    for k,v in required.items():
        require(type(a.get(k)) is type(v) and a.get(k)==v,'network admission binding: '+k)
    require(REVIEW.exists(),'missing independent preparation review')
    rb=REVIEW.read_bytes();review=json.loads(rb)
    require(hashlib.sha256(rb).hexdigest()==a.get('review_sha256'),'review SHA')
    require(review.get('passed') is True and review.get('collector_preparation_passed') is True,'review not passed')
    require(review.get('network_collection_authorized') is False,'preparation review scope')
    require(review.get('source_model_admission') is False and review.get('predictor_admission') is False,'review model scope')
    require(review.get('code_digest')==code_digest(),'review/code mismatch')
    require(review.get('request_plan_sha256')==PLAN_SHA,'review/plan mismatch')
    current=head or subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    commit=a.get('root_commit','')
    require(re.fullmatch('[a-f0-9]{40}',commit) is not None,'root commit SHA')
    require(contains(commit,current),'root commit not in current history')
    paths=[HERE/n for n in code_seal()]+[METHOD/'DENSE_REQUESTS.csv',METHOD/'DENSE_ORIGINS.csv',REVIEW]
    for p in paths:
        require(reader(str(p.relative_to(REPO)),commit)==p.read_bytes(),'uncommitted source binding: '+p.name)
    return a

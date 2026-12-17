"""Independent fake-git root-grant guards, no dataset transport or imports."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json,subprocess
from ..source_cboe_dated_close_pilot import admission as A
from ..source_cboe_dated_close_pilot.contract import Stop,SERIES,url,BODY_CAP,TOTAL_CAP

def denied(fn):
    try:fn()
    except Stop:return
    raise AssertionError('unsafe metadata grant accepted')

def check():
    review=dict(passed=True,preparation_only=True,network_collection_authorized=False,code_digest=A.code_digest())
    reviewbytes=json.dumps(review).encode();path=A.HERE/'ROOT_NETWORK_GRANT.json';original_bytes=Path.read_bytes;original_text=Path.read_text;original_exists=Path.exists
    def scenario(mutate=None,bad=None,ancestor=True,selected=path):
        def bytes_(p):return reviewbytes if p==A.REVIEW else json.dumps(grant).encode() if p==path else original_bytes(p)
        def text(p,*args,**kwargs):return bytes_(p).decode() if p in (A.REVIEW,path) else original_text(p,*args,**kwargs)
        with patch.object(Path,'read_bytes',bytes_),patch.object(Path,'read_text',text),patch.object(Path,'exists',lambda p:True if p==path else original_exists(p)):
            grant=dict(scope=A.SCOPE,network_collection_authorized=True,source_numeric_parsing_authorized=False,source_model_admission=False,predictor_admission=False,code_digest=A.code_digest(),review_sha256=A.sha(A.REVIEW),discovery_sha256=A.sha(A.HERE/'DISCOVERY.json'),scope_decision_sha256=A.sha(A.SCOPE_DECISION),maximum_requests=2,body_cap_per_artifact=BODY_CAP,maximum_observed_body_bytes=TOTAL_CAP,workers=2,timeout_seconds=30,automatic_retry=False,prefix_start='2014-01-01',prefix_end='2018-12-31',artifact_urls={s:url(s) for s in SERIES},root_commit='a'*40)
            if mutate:grant.update(mutate)
            def git(args,**kwargs):
                assert args[0]=='git'
                if args[1]=='merge-base':return SimpleNamespace(returncode=0 if ancestor else 1,stdout=b'')
                assert args[1]=='show';file=A.REPO/args[2].split(':',1)[1]
                return SimpleNamespace(returncode=0,stdout=b'CHANGED' if file==bad else bytes_(file))
            with patch.object(subprocess,'run',git):return A.authorize(selected)
    scenario()
    for file in A.sealed_paths()+[path]:denied(lambda file=file:scenario(bad=file))
    for key,value in [('network_collection_authorized',False),('source_numeric_parsing_authorized',True),('source_model_admission',True),('predictor_admission',True),('maximum_requests',3),('body_cap_per_artifact',BODY_CAP+1),('maximum_observed_body_bytes',TOTAL_CAP+1),('workers',3),('automatic_retry',True),('prefix_end','2026-01-01'),('root_commit','BAD')]:denied(lambda key=key,value=value:scenario({key:value}))
    denied(lambda:scenario({'artifact_urls':{'VIX':'https://evil.invalid/x'}}));denied(lambda:scenario(ancestor=False));denied(lambda:A.authorize(None))
    return dict(passed=True,sealed_input_mutations=len(A.sealed_paths())+1,capability_mutations=13,root_grant_HEAD_bound=True,ancestor_required=True,HTTP_requests=0)

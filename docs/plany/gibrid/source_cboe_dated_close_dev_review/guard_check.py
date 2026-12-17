"""Independent fake-git value-purpose guard; no price payload opens."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json,subprocess
from ..source_cboe_dated_close_dev import admission as A
from ..source_cboe_dated_close_dev.reader import Stop

def denied(fn):
    try:fn()
    except Stop:return
    raise AssertionError('unsafe CLOSE grant accepted')

def check():
    review=dict(passed=True,preparation_only=True,actual_CLOSE_numeric_authorized=False,code_digest=A.code_digest());reviewbytes=json.dumps(review).encode()
    path=A.HERE/'ROOT_DEV_VALUE_GRANT.json';original_bytes=Path.read_bytes;original_text=Path.read_text;original_exists=Path.exists
    def scenario(mutate=None,bad=None,ancestor=True):
        def bytes_(p):return reviewbytes if p==A.REVIEW else json.dumps(grant).encode() if p==path else original_bytes(p)
        def text(p,*args,**kwargs):return bytes_(p).decode() if p in (A.REVIEW,path) else original_text(p,*args,**kwargs)
        with patch.object(Path,'read_bytes',bytes_),patch.object(Path,'read_text',text),patch.object(Path,'exists',lambda p:True if p==path else original_exists(p)):
            grant=dict(scope=A.SCOPE,DEV_CLOSE_validation_authorized=True,network_collection_authorized=False,source_model_admission=False,predictor_admission=False,code_digest=A.code_digest(),review_sha256=A.sha(A.REVIEW),inputs_sha256=A.sha(A.HERE/'INPUTS.json'),field='CLOSE',series=['VIX','VIX3M'],prefix_start='2014-01-01',prefix_end='2018-12-31',root_commit='a'*40)
            if mutate:grant.update(mutate)
            def git(args,**kwargs):
                assert args[0]=='git'
                if args[1]=='merge-base':return SimpleNamespace(returncode=0 if ancestor else 1,stdout=b'')
                file=A.REPO/args[2].split(':',1)[1]
                return SimpleNamespace(returncode=0,stdout=b'CHANGED' if file==bad else bytes_(file))
            with patch.object(subprocess,'run',git):return A.authorize(path)
    scenario()
    for p in A.sealed_paths()+[path]:denied(lambda p=p:scenario(bad=p))
    cases=[('DEV_CLOSE_validation_authorized',False),('network_collection_authorized',True),('source_model_admission',True),('predictor_admission',True),('field','OPEN'),('series',['VIX','VVIX']),('prefix_start','2013-01-01'),('prefix_end','2019-12-31'),('root_commit','BAD'),('code_digest','BAD'),('review_sha256','BAD'),('inputs_sha256','BAD')]
    for key,value in cases:denied(lambda key=key,value=value:scenario({key:value}))
    denied(lambda:scenario(ancestor=False));denied(lambda:A.authorize(None))
    return dict(passed=True,metadata_paths_sealed=len(A.sealed_paths())+1,negative_fields=len(cases),root_grant_HEAD_bound=True,ancestor_required=True,source_value_reads=0,network_calls=0)

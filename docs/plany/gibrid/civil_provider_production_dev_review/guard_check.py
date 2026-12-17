"""Independent fake shared-key purpose guards; no raw source/oracle/model data."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace
import json,ast
from ..civil_provider_production_dev import guard as G
from ..civil_provider_production_dev.coverage_fixture import install,write

def denied(fn):
    try:fn()
    except G.Stop:return
    raise AssertionError('unsafe production DEV purpose admitted')

def check():
    assert json.loads((G.DOC/'READ_AUTH.json').read_text())['read_allowed'] is False
    denied(G.preflight)
    from ..civil_provider_production_dev.primary import runtime
    denied(lambda:runtime(None))
    with TemporaryDirectory() as tmp:
        root=Path(tmp);doc=root/'dev';doc.mkdir();(root/'code.py').write_text('pure code')
        cov,proof,sig=install(root,doc)
        auth=dict(scope=G.SCOPE,read_allowed=True,endpoints=['2016-12-31','2018-12-31'],availability_policy='DATED_DAILYBAR_REPLAY_V1',source_helper='models_v2.gl3v.gibrid.screen591.source',metrics_allowed=False,final_panels_allowed=False,oracle_as_input_allowed=False,independent_verdict='review.json');write(doc/'READ_AUTH.json',auth)
        lock=dict(scope=G.SCOPE,availability_policy=auth['availability_policy'],files={'code.py':G.digest(root/'code.py')},sealed_dependencies={});write(doc/'SOURCE_CODE_LOCK.json',lock)
        review=dict(scope=G.SCOPE,source_code_review_passed=True,read_allowed=True,authorization_sha256=G.digest(doc/'READ_AUTH.json'),source_code_lock_sha256=G.digest(doc/'SOURCE_CODE_LOCK.json'),coverage_sha256=G.digest(cov),coverage_proof_sha256=G.digest(proof),coverage_signature_sha256=G.digest(sig));write(root/'review.json',review)
        grant=dict(scope=G.SCOPE,read_allowed=True,authorization_sha256=G.digest(doc/'READ_AUTH.json'),source_code_lock_sha256=G.digest(doc/'SOURCE_CODE_LOCK.json'),independent_review_sha256=G.digest(root/'review.json'),coverage_sha256=G.digest(cov),coverage_proof_sha256=G.digest(proof),coverage_signature_sha256=G.digest(sig),metrics_allowed=False,final_panels_allowed=False,oracle_as_input_allowed=False,root_commit='a'*40);write(doc/'ROOT_DEV_GRANT.json',grant)
        sealed={p:p.read_bytes() for p in root.rglob('*') if p.is_file()}
        def frozen(p,commit='HEAD'):
            if p.read_bytes()!=sealed[p]:raise G.Stop('unfrozen bytes')
        with patch.object(G,'DOC',doc),patch.object(G,'ROOT',root),patch.object(G,'EXPECTED_ROOT',root.resolve()),patch.object(G,'frozen',frozen),patch.object(G.subprocess,'check_output',return_value='gl3-v-gibrid\n'),patch.object(G.subprocess,'run',return_value=SimpleNamespace(returncode=0)):
            permit=G.preflight();G.require(permit)
            for k,val in [('metrics_allowed',True),('final_panels_allowed',True),('oracle_as_input_allowed',True),('endpoints',['2025-12-31']),('source_helper','OTHER'),('availability_policy','UNKNOWN')]:
                write(doc/'READ_AUTH.json',{**auth,k:val});sealed[doc/'READ_AUTH.json']=(doc/'READ_AUTH.json').read_bytes();denied(G.preflight)
            write(doc/'READ_AUTH.json',auth);sealed[doc/'READ_AUTH.json']=(doc/'READ_AUTH.json').read_bytes()
            (root/'code.py').write_text('CHANGED');denied(G.preflight);(root/'code.py').write_text('pure code')
            v=json.loads(sig.read_text());write(sig,{**v,'model_admission':True});sealed[sig]=sig.read_bytes();denied(G.preflight);write(sig,v);sealed[sig]=sig.read_bytes()
            write(doc/'READ_AUTH.json',{**auth,'read_allowed':False});sealed[doc/'READ_AUTH.json']=(doc/'READ_AUTH.json').read_bytes();denied(lambda:G.require(permit))
    tree=ast.parse((G.DOC/'guard.py').read_text());pre=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='preflight')
    imported=next(n.lineno for n in ast.walk(pre) if isinstance(n,ast.ImportFrom) and n.module=='coverage')
    loop=next(n for n in pre.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='key')
    assert imported>loop.end_lineno
    return dict(passed=True,pure_only=True,lock_before_coverage_import=True,revoked_permit_denied=True,source_oracle_reads=0)

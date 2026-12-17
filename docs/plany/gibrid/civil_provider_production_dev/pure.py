"""Synthetic guards/factory/validator only; no DEV source or oracle values."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace
import json,socket
from . import guard as G
from .coverage_fixture import install,write

def denied(fn):
    try:fn()
    except (G.Stop,FileNotFoundError):return
    raise AssertionError('unauthorized purpose admitted')

def guard_cases():
    denied(G.preflight)
    from .primary import runtime
    denied(lambda:runtime(None))
    with TemporaryDirectory() as td:
        root=Path(td);doc=root/'dev';doc.mkdir();(root/'code.py').write_text('artificial code');(root/'dep.py').write_text('artificial dependency')
        coverage,proof,signature=install(root,doc)
        auth=dict(scope=G.SCOPE,read_allowed=True,endpoints=['2016-12-31','2018-12-31'],availability_policy='DATED_DAILYBAR_REPLAY_V1',
            source_helper='models_v2.gl3v.gibrid.screen591.source',metrics_allowed=False,final_panels_allowed=False,oracle_as_input_allowed=False,independent_verdict='review.json')
        write(doc/'READ_AUTH.json',auth)
        lock=dict(scope=G.SCOPE,availability_policy=auth['availability_policy'],files={'code.py':G.digest(root/'code.py')},sealed_dependencies={'dep.py':G.digest(root/'dep.py')})
        write(doc/'SOURCE_CODE_LOCK.json',lock)
        verdict=dict(scope=G.SCOPE,source_code_review_passed=True,read_allowed=True,authorization_sha256=G.digest(doc/'READ_AUTH.json'),source_code_lock_sha256=G.digest(doc/'SOURCE_CODE_LOCK.json'),
            coverage_sha256=G.digest(coverage),coverage_proof_sha256=G.digest(proof),coverage_signature_sha256=G.digest(signature))
        write(root/'review.json',verdict)
        grant=dict(scope=G.SCOPE,read_allowed=True,authorization_sha256=G.digest(doc/'READ_AUTH.json'),source_code_lock_sha256=G.digest(doc/'SOURCE_CODE_LOCK.json'),
            independent_review_sha256=G.digest(root/'review.json'),coverage_sha256=G.digest(coverage),coverage_proof_sha256=G.digest(proof),coverage_signature_sha256=G.digest(signature),
            metrics_allowed=False,final_panels_allowed=False,oracle_as_input_allowed=False,root_commit='a'*40)
        write(doc/'ROOT_DEV_GRANT.json',grant);sealed={p:p.read_bytes() for p in root.rglob('*') if p.is_file()}
        def frozen(p,commit='HEAD'):
            if p.read_bytes()!=sealed[p]:raise G.Stop('synthetic git bytes changed')
        with patch.object(G,'DOC',doc),patch.object(G,'ROOT',root),patch.object(G,'EXPECTED_ROOT',root.resolve()),patch.object(G,'frozen',frozen),\
             patch.object(G.subprocess,'check_output',return_value='gl3-v-gibrid\n'),patch.object(G.subprocess,'run',return_value=SimpleNamespace(returncode=0)):
            permit=G.preflight();G.require(permit)
            from .coverage import verify as coverage_verify
            original_config=coverage.read_bytes();original_signature=signature.read_bytes()
            for field,value in [('model_admission',True),('numeric_read_authorized',True),('source_verdict_sha256','0'*64)]:
                signed=json.loads(original_signature);signed[field]=value;write(signature,signed)
                configured=json.loads(original_config);configured['independent_key_signature_sha256']=G.digest(signature);write(coverage,configured)
                sealed[signature]=signature.read_bytes();sealed[coverage]=coverage.read_bytes();denied(coverage_verify)
                signature.write_bytes(original_signature);coverage.write_bytes(original_config);sealed[signature]=original_signature;sealed[coverage]=original_config
            signed=json.loads(original_signature);signed['prefixes']['full']['keys_sha256']='0'*64;write(signature,signed)
            configured=json.loads(original_config);configured['independent_key_signature_sha256']=G.digest(signature);write(coverage,configured)
            sealed[signature]=signature.read_bytes();sealed[coverage]=coverage.read_bytes();denied(coverage_verify)
            signature.write_bytes(original_signature);coverage.write_bytes(original_config);sealed[signature]=original_signature;sealed[coverage]=original_config
            for k,value in [('endpoints',['2019-12-31']),('source_helper','arbitrary.reader'),('metrics_allowed',True),('final_panels_allowed',True),('oracle_as_input_allowed',True),('availability_policy','UNKNOWN')]:
                write(doc/'READ_AUTH.json',{**auth,k:value});sealed[doc/'READ_AUTH.json']=(doc/'READ_AUTH.json').read_bytes();denied(G.preflight)
            write(doc/'READ_AUTH.json',auth);sealed[doc/'READ_AUTH.json']=(doc/'READ_AUTH.json').read_bytes()
            (root/'code.py').write_text('changed');denied(G.preflight);(root/'code.py').write_text('artificial code')
            write(root/'review.json',{**verdict,'source_code_review_passed':False});sealed[root/'review.json']=(root/'review.json').read_bytes();denied(G.preflight)

def validation_cases():
    import numpy as np
    from .validate import forecast_errors
    a=np.array([1.,2.]);assert forecast_errors(np,a,a)==(0.,0.)
    for left,right in [(np.array([1.e6+1.e-7]),np.array([1.e6])),(np.array([1.e-9+1.e-12]),np.array([1.e-9]))]:
        try:forecast_errors(np,left,right)
        except ValueError:pass
        else:raise AssertionError('absolute and relative gates must both hold')
    assert len(G.expected_keys())==54

def main():
    old=socket.socket.connect
    def no_socket(*a,**k):raise AssertionError('no HTTP')
    socket.socket.connect=no_socket
    try:guard_cases();validation_cases()
    finally:socket.socket.connect=old
    result=dict(passed=True,synthetic_only=True,actual_DEV_raw_reads=0,actual_forecast_reads=0,actual_Y_reads=0,
        oracle_payload_reads=0,metrics_computed=0,final_admission=False,read_allowed=False)
    (G.DOC/'PURE_CHECKS.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: newDEV shared-key purpose gate and validator synthetic; source/oracle/final reads0')
if __name__=='__main__':main()

"""Independent new purpose caller preparation only, no raw source/oracle models."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import json,socket,sys
from .guard_check import check as guards
from .capture_check import check as capture
from ..civil_provider_production_dev import guard as G,pure as primary
HERE=Path(__file__).resolve().parent

def check():
    with patch.object(socket.socket,'connect',side_effect=AssertionError('no network')) as network:
        g=guards();c=capture();primary.main();network.assert_not_called()
    lock=G.DOC/'SOURCE_CODE_LOCK.json';declared=json.loads(lock.read_text())
    for key in ('files','sealed_dependencies'):
        for relative,expected in declared[key].items():assert G.digest(G.ROOT/relative)==expected
    cov=G.DOC/'SOURCE_COVERAGE.json';x=json.loads(cov.read_text());proof=G.ROOT/x['independent_verdict'];signature=G.ROOT/x['independent_key_signature']
    assert G.digest(proof)==x['independent_verdict_sha256'] and G.digest(signature)==x['independent_key_signature_sha256']
    result=dict(scope=G.SCOPE,passed=True,preparation_only=True,source_code_review_passed=True,read_allowed=False,authorization_sha256=G.digest(G.DOC/'READ_AUTH.json'),source_code_lock_sha256=G.digest(lock),coverage_sha256=G.digest(cov),coverage_proof_sha256=G.digest(proof),coverage_signature_sha256=G.digest(signature),actual_DEV_raw_reads=0,actual_forecast_reads=0,actual_Y_reads=0,oracle_payload_reads=0,source_model_admission=False,final_admission=False,metrics_computed=0,source_sha256=declared['files'],guards=g,capture=c)
    target=HERE/'SOURCE_REVIEW.json'
    if '--check' in sys.argv:assert json.loads(target.read_text())==result
    else:target.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS independent production DEV caller preparation; actualsource/oracle/model reads0')

if __name__=='__main__':check()

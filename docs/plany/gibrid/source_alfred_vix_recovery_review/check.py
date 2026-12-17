"""Independent recovery preparation. All HTTP/socket activity denied."""
from pathlib import Path
from unittest.mock import patch
import hashlib,json,socket,sys
from .plan_check import verify as plan_check
from .pure import run as pure
from .bindings import run as bindings
from .transport_check import run as transport
from .seal_mutations import run as mutations
from ..source_alfred_vix_recovery import contract as R
HERE=Path(__file__).resolve().parent


def verify():
    calls=[]
    def no_socket(*args,**kwargs):calls.append(1);raise AssertionError('network forbidden in review')
    work_before=(R.HERE/'work_v2').exists()
    with patch.object(socket.socket,'connect',no_socket):
        plan=plan_check();p=pure();b=bindings();t=transport();m=mutations()
        assert not calls
    assert (R.HERE/'work_v2').exists()==work_before
    snapshot=json.loads((R.HERE/'RECOVERY_PLAN.json').read_text())
    return dict(passed=True,recovery_preparation_passed=True,network_collection_authorized=False,
        source_model_admission=False,predictor_admission=False,code_digest=R.code_digest(),
        recovery_plan_sha256=R.plan_sha(),old_seal_sha256=snapshot['old_seal_sha256'],
        original_failure_result_sha256=snapshot['original_failure_result_sha256'],
        network_requests=0,original_failure_cause='UNKNOWN',plan=plan,
        pure=p,bindings=b,transport=t,old_seal_mutations=m,
        source_code_sha256=R.code_seal())


if __name__=='__main__':
    result=verify();p=HERE/'validation.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:p.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: independent recovery preparation only; no HTTP/model admission')

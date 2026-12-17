"""Independent bounded-probe preparation; no actual HTTP or source numerics."""
from pathlib import Path
from unittest.mock import patch
import json,socket,sys
from .pure import run as pure
from .guards import run as guards
from .flow import run as flow
from ..source_alfred_bulk_civil_probe import admission as A,synthetic as P
HERE=Path(__file__).resolve().parent


def verify():
    before=(A.HERE/'work').exists();old_bank=A.sha(A.BANK);old_diag=A.sha(A.DIAG)
    def no_socket(*a,**k):raise AssertionError('no HTTP in probe preparation')
    with patch.object(socket.socket,'connect',no_socket):
        p=pure();g=guards();f=flow();P.main()
    assert (A.HERE/'work').exists()==before and A.sha(A.BANK)==old_bank and A.sha(A.DIAG)==old_diag
    return dict(passed=True,preparation_only=True,network_collection_authorized=False,
        source_model_admission=False,predictor_admission=False,network_calls=0,
        actual_source_numeric_reads=0,code_digest=A.code_digest(),
        code_sha256={str(x.relative_to(A.BASE)):A.sha(x) for x in A.paths()},
        bank_snapshot_sha256=old_bank,original_diagnosis_sha256=old_diag,
        maximum_requests=12,maximum_body_bytes=96012,workers=2,
        timeout_is_socket_operation_not_wall_deadline=True,
        source_semantic_admission=False,normal_coed_D_not_validity_proof=True,
        original_full_bank_gate_remains_FALSE=True,pure=p,guards=g,flow=f)


if __name__=='__main__':
    result=verify();p=HERE/'validation.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:p.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: independent six-key probe preparation; real HTTP/numeric0')

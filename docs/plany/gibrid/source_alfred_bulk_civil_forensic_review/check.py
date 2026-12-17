"""Independent forensic-only preparation. Does not grant actual numeric reads."""
from pathlib import Path
from unittest.mock import patch
import json,socket,sys
from .pure import run as pure
from .guards import run as guards
from ..source_alfred_bulk_civil_forensic import admission as A,synthetic as P
HERE=Path(__file__).resolve().parent


def verify():
    before=(A.HERE/'ACTUAL_FORENSIC_RESULT.json').exists();old=A.sha(A.STOP);diag=A.sha(A.DIAG)
    def no_socket(*a,**k):raise AssertionError('no HTTP in forensic preparation')
    with patch.object(socket.socket,'connect',no_socket):p=pure();g=guards();P.main()
    assert (A.HERE/'ACTUAL_FORENSIC_RESULT.json').exists()==before and A.sha(A.STOP)==old and A.sha(A.DIAG)==diag
    stop=json.loads(A.STOP.read_text());assert stop['passed'] is False and stop['numeric_conversion_phase_reached'] is False
    return dict(passed=True,preparation_only=True,actual_numeric_authorized=False,
        forensic_only=True,wholebank_passed=False,source_semantic_admission=False,
        source_model_admission=False,predictor_admission=False,network_calls=0,
        actual_source_numeric_reads=0,production_states_emitted=0,code_digest=A.code_digest(),
        code_sha256={str(x.relative_to(A.BASE)):A.sha(x) for x in A.paths()},
        original_stop_sha256=old,future_diagnosis_sha256=diag,
        original_future_criterion_remains_FALSE=True,pure=p,guards=g)


if __name__=='__main__':
    result=verify();p=HERE/'validation.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:p.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: independent forensic-only preparation; real numeric/HTTP0, wholebank gate FALSE')

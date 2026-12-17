"""Independent parity preparation: artificial data only, actual rows remain closed."""
from pathlib import Path
from unittest.mock import patch
import hashlib,json,socket,sys
from .pure import run as pure
from .guards import run as guards
from ..source_alfred_bulk_parity import admission as A,synthetic as P
HERE=Path(__file__).resolve().parent


def verify():
    calls=[];before=(A.HERE/'ACTUAL_PARITY_RESULT.json').exists()
    def no_socket(*args,**kwargs):calls.append(1);raise AssertionError('no network in parity review')
    with patch.object(socket.socket,'connect',no_socket):
        p=pure();g=guards();P.main();assert not calls
    assert (A.HERE/'ACTUAL_PARITY_RESULT.json').exists()==before
    return dict(passed=True,preparation_only=True,actual_numeric_parity_admission=False,
        source_model_admission=False,predictor_admission=False,network_calls=0,
        actual_CSV_rows_read=0,actual_model_or_target_reads=0,code_digest=A.code_digest(),
        pure=p,guards=g,primary_code_sha256={f.name:A.sha(f) for f in sorted(A.HERE.glob('*.py'))},
        bound_metadata_sha256={str(p.relative_to(A.REPO)):A.sha(p) for p in (A.SCHEMA,A.SCHEMA_REVIEW,A.BINDINGS,A.HERE/'PLAN.md')})


if __name__=='__main__':
    result=verify();p=HERE/'validation.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:p.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: independent exact-parity preparation; actual rows/model/HTTP0')

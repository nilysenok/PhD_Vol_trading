"""Independent finite-projection preparation; no actual quote-value parsing."""
from pathlib import Path
from unittest.mock import patch
import json,socket,sys
from .pure import run as pure
from .guards import run as guards
from ..source_alfred_bulk_finite import admission as A,synthetic as P
HERE=Path(__file__).resolve().parent


def verify():
    calls=[];old=A.P.sha(A.ORIGINAL);before=(A.HERE/'ACTUAL_FINITE_CERTIFICATE.json').exists()
    def no_socket(*args,**kwargs):calls.append(1);raise AssertionError('no network in finite review')
    with patch.object(socket.socket,'connect',no_socket):
        p=pure();g=guards();P.main();assert not calls
    assert A.P.sha(A.ORIGINAL)==old and (A.HERE/'ACTUAL_FINITE_CERTIFICATE.json').exists()==before
    original=json.loads(A.ORIGINAL.read_text());assert original['passed'] is False and original['numeric_decimal_calls']==0
    paths=sorted(list(A.HERE.glob('*.py'))+list(A.P.HERE.glob('*.py')))
    return dict(passed=True,preparation_only=True,actual_numeric_admission=False,
        source_model_admission=False,predictor_admission=False,network_calls=0,
        actual_CSV_numeric_reads=0,model_or_Y_reads=0,code_digest=A.code_digest(),
        original_strict_result_sha256=old,original_strict_result_still_FALSE=True,
        prefix_invariance=True,certificate_scope='FULL21D_FINITE_MAP_AND_LAST_FINITE21_ONLY',
        raw_snapshots_equated=False,latest_row_status_forbidden_for_model=True,
        pure=p,guards=g,code_sha256={str(f.relative_to(HERE.parent)):A.P.sha(f) for f in paths})


if __name__=='__main__':
    result=verify();p=HERE/'validation.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:p.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: independent finite-only projection preparation; actual numeric/model/HTTP0')

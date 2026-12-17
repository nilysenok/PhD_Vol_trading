"""Independent source-bank audit preparation: no actual quote-value reads."""
from pathlib import Path
from unittest.mock import patch
import json,socket,sys
from .pure import run as pure
from .guards import run as guards
from ..source_alfred_bulk_civil_audit import admission as A,synthetic as P
from ..source_alfred_bulk_civil_audit.snapshot import sha
HERE=Path(__file__).resolve().parent


def verify():
    output=A.HERE/'ACTUAL_SOURCE_AUDIT.json';before=output.exists()
    def no_socket(*a,**k):raise AssertionError('no HTTP in preparation')
    with patch.object(socket.socket,'connect',no_socket):
        p=pure();g=guards();P.main()
    assert output.exists()==before
    bank=A.HERE/'BANK_CHECKPOINT_REVIEWED.json';v2=A.HERE/'V2_CHECKPOINT_LOCAL.json'
    metadata=json.loads(bank.read_text());checkpoint=json.loads(v2.read_text())
    assert len(metadata['carriers'])==28 and len(metadata['derived'])==3334
    assert metadata['numeric_values_read'] is False and checkpoint['numeric_values_read'] is False
    return dict(passed=True,preparation_only=True,actual_numeric_admission=False,
        source_model_admission=False,predictor_admission=False,network_calls=0,
        actual_source_numeric_reads=0,RussianY_or_forecast_reads=0,code_digest=A.code_digest(),
        bank_snapshot_sha256=sha(bank),v2_snapshot_sha256=sha(v2),
        exact_finite_maps_required=True,no_tolerance_or_fill=True,
        paired_same_observation_only=True,raw_carriers_not_equated=True,
        code_sha256={str(f.relative_to(A.BASE)):sha(f) for f in A.code_paths()},pure=p,guards=g)


if __name__=='__main__':
    result=verify();p=HERE/'validation.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:p.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: independent full-bank source-audit preparation; actual numeric/model/HTTP0')

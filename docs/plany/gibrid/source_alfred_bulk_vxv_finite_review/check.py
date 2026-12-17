"""Independent VXV preparation only: metadata and artificial quotes."""
from pathlib import Path
from unittest.mock import patch
import json,socket,sys
from .guards import run as guards
from ..source_alfred_bulk_finite_review.pure import run as pure
from ..source_alfred_bulk_vxv_finite import admission as A,synthetic as P
HERE=Path(__file__).resolve().parent

def verify():
    original=A.BASE/'source_alfred_bulk_parity/ACTUAL_PARITY_RESULT.json'
    old=A.P.sha(original);before=(A.HERE/'ACTUAL_FINITE_CERTIFICATE.json').exists()
    def no_socket(*a,**k):raise AssertionError('HTTP forbidden')
    with patch.object(socket.socket,'connect',no_socket):
        p=pure();g=guards();P.main()
    assert A.P.sha(original)==old and (A.HERE/'ACTUAL_FINITE_CERTIFICATE.json').exists()==before
    metadata=json.loads(A.METADATA.read_text())
    actual_review=A.BASE/'source_alfred_bulk_vxv_resume_review/metadata_validation.json'
    reviewed=json.loads(actual_review.read_text())
    assert metadata['passed'] is True and metadata['numeric_values_parsed'] is False
    assert reviewed['passed'] is True and reviewed['numeric_values_parsed'] is False
    assert reviewed['ZIP_sha256']==metadata['zip_sha256']==A.ZIP_SHA
    assert metadata['csv_header']==['observation_date','VXVCLS_20140607','VXVCLS_20180103']
    assert json.loads(original.read_text())['passed'] is False
    return dict(passed=True,preparation_only=True,actual_numeric_admission=False,
        source_model_admission=False,predictor_admission=False,network_calls=0,
        actual_CSV_numeric_reads=0,model_or_Y_reads=0,code_digest=A.code_digest(),
        certificate_scope='VXVCLS_FULL21D_FINITE_MAP_AND_LAST_FINITE21_ONLY',
        zip_sha256=A.ZIP_SHA,metadata_sha256=A.P.sha(A.METADATA),
        actual_metadata_review_sha256=A.P.sha(actual_review),
        original_VIX_strict_FALSE_sha256=old,raw_snapshots_equated=False,
        pure=p,guards=g,code_sha256={str(f.relative_to(A.BASE)):A.P.sha(f)
            for f in sorted(list(A.HERE.glob('*.py'))+A.dependency_paths())})

if __name__=='__main__':
    result=verify();p=HERE/'validation.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:p.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: VXV finite preparation, actual source numeric/model/HTTP0')

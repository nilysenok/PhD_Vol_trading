"""VXV binding fixtures only; actual source values remain unopened."""
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import json,socket
from ..source_alfred_bulk_parity import synthetic as F
from ..source_alfred_bulk_parity.metadata import ParityStop
from ..source_alfred_bulk_finite.finite import compare
from ..source_alfred_bulk_finite.state import selected_state
from . import admission as A
from .runner import run
HERE=Path(__file__).resolve().parent
SCHEMA=replace(F.SCHEMA,series='VXVCLS')

def blob(data=None):
    return F.archive((data if data is not None else F.BULK).replace('VIXCLS','VXVCLS'),F.README.replace('VIXCLS','VXVCLS'))

def refs():
    a,b=F.refs();b={k:v.replace(b'VIXCLS',b'VXVCLS') for k,v in b.items()}
    for r in a:r.update(series='VXVCLS',body_sha256=sha256(b[r['body']]).hexdigest())
    return a,b

def main():
    old=socket.socket.connect
    def no_socket(*a,**k):raise AssertionError('no HTTP')
    socket.socket.connect=no_socket
    try:
        a,b=refs();out=compare(blob(),SCHEMA,a,b)
        assert out['passed'] and out['selected_state_api_equal'] and not out['strict_grid_parity']
        calls=[]
        def spy(x):calls.append(x);return Decimal(x)
        for data in (F.BULK.replace('2018-01-03,.,12','2018-01-03,SECRET,12'),
                     F.BULK.replace('VIXCLS_20140607','WRONG_20140607'),
                     F.BULK.replace('2014-06-06,11.000,20','2014-06-05,10,20\n2014-06-06,11.000,20')):
            calls.clear()
            try:compare(blob(data),SCHEMA,a,b,number=spy)
            except ParityStop:pass
            else:raise AssertionError('mutation admitted')
            assert not calls
        # Terminal carrier missing does not overwrite prior finite state.
        state=selected_state({'2014-06-06':'11'},'2014-06-07',True)
        assert selected_state({'2014-06-06':'11','2014-06-07':'.'},'2014-06-07',True)==state
        with patch.object(Path,'read_bytes',side_effect=AssertionError('body before grant')):
            try:run(None)
            except ParityStop:pass
            else:raise AssertionError('no grant admitted')
        report=dict(passed=True,synthetic_only=True,actual_numeric_reads=0,HTTP=0,
            code_digest=A.code_digest(),source_model_admission=False,predictor_admission=False)
    finally:socket.socket.connect=old
    (HERE/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: VXV finite binding fixtures; actual numeric/model/HTTP0')

if __name__=='__main__':main()

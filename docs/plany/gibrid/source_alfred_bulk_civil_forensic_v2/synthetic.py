"""Artificial all-case diagnostics, no actual source/HTTP/model reads."""
from pathlib import Path
from decimal import Decimal
from unittest.mock import patch
import json,socket
from . import admission as A
from .compare import compare_all,value_sha
from .runner import run
from ..source_alfred_bulk_parity.metadata import ParityStop
HERE=Path(__file__).resolve().parent

def main():
    old=socket.socket.connect
    def no_socket(*a,**k):raise AssertionError('no HTTP')
    socket.socket.connect=no_socket
    try:
        a={('VIXCLS','2014-06-07'):{'2014-06-06':Decimal('11'),'2014-06-07':Decimal('12')},
           ('VXVCLS','2014-06-07'):{'2014-06-06':Decimal('13.000000000000000000000000000001')}}
        b={('VIXCLS','2014-06-07'):{'2014-06-06':Decimal('11.000')},
           ('VXVCLS','2014-06-07'):{'2014-06-06':Decimal('13.000000000000000000000000000002'),'2014-06-05':Decimal('-1')}}
        result=compare_all(a,b)
        assert result['compared_keys']==2 and result['support_mismatch_keys']==2 and result['value_mismatch_keys']==1
        assert result['bank_only_dates']==1 and result['solo_only_dates']==1 and result['value_mismatch_dates']==1
        assert result['any_mismatch_keys']==2 and result['equal_common_dates']==1
        assert value_sha(Decimal('11'))==value_sha(Decimal('11.000'))
        assert value_sha(Decimal('-0'))==value_sha(Decimal('0'))
        assert '13.000000000000000000000000000001' not in json.dumps(result)
        assert compare_all(a,a)['any_mismatch_keys']==0
        with patch.object(Path,'read_bytes',side_effect=AssertionError('actual body before rootgrant')):
            try:run(None)
            except ParityStop:pass
            else:raise AssertionError('no rootgrant admitted')
        report=dict(passed=True,synthetic_only=True,actual_numeric_reads=0,HTTP=0,
            code_digest=A.code_digest(),source_model_admission=False,predictor_admission=False,
            all_mismatches_reported=True,production_states_emitted=0)
    finally:socket.socket.connect=old
    (HERE/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: ALL-key mismatch diagnostic synthetic; actual source/model/HTTP0')

if __name__=='__main__':main()

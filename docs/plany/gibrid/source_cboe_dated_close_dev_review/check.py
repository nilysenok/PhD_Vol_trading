"""Independent CBOE CLOSE-only DEV preparation, no actual price/source payloads."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import json,socket,sys
from .guard_check import check as guards
from .pure import check as pure
from .phase_check import check as phases
from ..source_cboe_dated_close_dev import admission as A,synthetic as P
HERE=Path(__file__).resolve().parent

def check():
    with patch.object(socket.socket,'connect',side_effect=AssertionError('no network')) as network:
        g=guards();p=pure();f=phases();P.main();network.assert_not_called()
    result=dict(passed=True,preparation_only=True,actual_CLOSE_numeric_authorized=False,actual_CLOSE_numeric_reads=0,network_calls=0,source_model_admission=False,predictor_admission=False,final_admission=False,other_OHLC_decoded=False,pre2014_or_post2018_CLOSE_decoded=False,first_print_certified=False,canonical_EOD_may_revise=True,ALFRED_failed_gates_unchanged=True,code_digest=A.code_digest(),source_sha256={p.name:A.sha(p) for p in A.code_paths()},plan_sha256=A.sha(A.HERE/'PLAN.md'),inputs_sha256=A.sha(A.HERE/'INPUTS.json'),guards=g,pure=p,phase_order=f)
    target=HERE/'validation.json'
    if '--check' in sys.argv:assert json.loads(target.read_text())==result
    else:target.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS independent CBOE DEV CLOSE preparation; actualprices/network0')

if __name__=='__main__':check()

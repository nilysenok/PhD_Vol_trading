"""Independent metadata pilot preparation seal. No dataset HTTP or OHLC decoder."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import json,socket,sys
from .guard_check import check as guard_check
from .pure import check as pure_check
from ..source_cboe_dated_close_pilot import admission as A,synthetic as P
from ..source_cboe_dated_close_pilot.discovery_check import verify_local
HERE=Path(__file__).resolve().parent

def check():
    with patch.object(socket.socket,'connect',side_effect=AssertionError('dataset HTTP forbidden during preparation')) as network:
        documentary=verify_local();pure=pure_check();guard=guard_check();P.main()
        network.assert_not_called()
    result=dict(passed=True,preparation_only=True,network_collection_authorized=False,dataset_HTTP_requests=0,numeric_values_parsed=False,OHLC_fields_decoded=False,first_print_certified=False,canonical_EOD_may_revise=True,source_model_admission=False,predictor_admission=False,final_admission=False,ALFRED_failed_gates_unchanged=True,code_digest=A.code_digest(),primary_sha256={p.name:A.sha(p) for p in A.code_paths()},plan_sha256=A.sha(A.HERE/'PLAN.md'),dependency_sha256={str(p.relative_to(A.REPO)):A.sha(p) for p in (A.SCOPE_DECISION,A.SOURCE_CONTRACT,A.HERE/'DISCOVERY.json',A.HERE/'DISCOVERY.md',A.HERE/'EXPOSURE_NOTE.md',A.HERE/'.gitignore')},documentary=documentary,pure=pure,guards=guard)
    target=HERE/'validation.json'
    if '--check' in sys.argv:assert json.loads(target.read_text())==result
    else:target.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS independent CBOE fixed2 metadata preparation; datasetHTTP0/OHLCdecode0')

if __name__=='__main__':check()

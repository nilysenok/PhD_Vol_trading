"""Independent API preparation replay; metadata and invented rows only."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import argparse,json,socket
from . import guard_check,pure
from ..source_cboe_dated_close_api import guard as G,api
HERE=Path(__file__).resolve().parent
PRIMARY=[*G.code_paths(),G.HERE/'PLAN.md',G.HERE/'INPUTS.json',G.HERE/'MODEL_READ_AUTH.json']
def check():
    with patch.object(socket,'socket',side_effect=AssertionError('network forbidden')):
        guards=guard_check.check();states=pure.check()
        with patch.object(Path,'read_bytes',side_effect=AssertionError('body before default authorization')):
            try:api.load(None)
            except G.Stop as exc:assert str(exc)=='STOP_MODEL_DEV_SOURCE_NOT_AUTHORIZED'
            else:raise AssertionError('default source permission accepted')
    return dict(passed=True,preparation_only=True,model_DEV_source_allowed=False,code_digest=G.code_digest(),
        primary_sha256={str(p.relative_to(G.ROOT)):sha256(p.read_bytes()).hexdigest() for p in PRIMARY},
        guard_checks=guards,state_checks=states,actual_API_loads=0,actual_CLOSE_reads=0,network_calls=0,
        model_runs=0,source_model_admission=False,predictor_admission=False,final_admission=False,
        scope=G.SCOPE,conditional_canonical_EOD=True,first_print_certified=False,ALFRED_failures_unchanged=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');args=p.parse_args();result=check()
    target=HERE/'validation.json';raw=(json.dumps(result,indent=2,sort_keys=True)+'\n').encode()
    if args.check:assert target.read_bytes()==raw,'API preparation bindings changed'
    else:target.write_bytes(raw)
    print('PASS independent CBOE DEV API preparation; actual API/CLOSE/network/model 0')
if __name__=='__main__':main()

"""Independent S11 static/pure code review, bound before any dataset HTTP."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import argparse,json,socket
from . import parser_pure as P,guard_pure as G,transport_pure as T,collector_pure as C,default_pure as D
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[3];SOURCE=HERE.parent/'source_s11_initial_plan'
OWN=('check.py','parser_pure.py','guard_pure.py','transport_pure.py','collector_pure.py','default_pure.py')
def sha(p):return sha256(p.read_bytes()).hexdigest()
def check():
    primary=json.loads((HERE/'PRIMARY_BINDINGS.json').read_text());lockpath=SOURCE/'SOURCE_CODE_LOCK.json';lock=json.loads(lockpath.read_text())
    assert sha(lockpath)=='cfe4f4b16c305c661227943fd54e21d07e56e64e20ef63101a6689248aa97c87' and lock['scope']=='S11_INITIAL_ANNUAL_PLAN_AS_RECORDED' and lock['files']==primary
    for relative,value in primary.items():assert sha(REPO/relative)==value,relative
    with patch.object(socket,'socket',side_effect=AssertionError('actual network forbidden')):
        tests={n:m.check() for n,m in [('parser',P),('guard',G),('wire_transport',T),('collector',C),('default',D)]}
    return dict(scope=lock['scope'],code_review_passed=True,preparation_only=True,source_code_lock_sha256=sha(lockpath),primary_sha256=primary,independent_code_sha256={n:sha(HERE/n) for n in OWN},tests=tests,
        allowed_future_collection='exact6 locked Fed annual release URLs only under separate root auth/grant',actual_HTTP=0,actual_source_bytes_read=0,conditional_clock_assumption_only=True,historical_PIT_proven=False,source_admitted=False,model_features_allowed=False,price_RV_Y_allowed=False,fit=0,metrics=0)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args();result=check();raw=(json.dumps(result,sort_keys=True,indent=2)+'\n').encode();target=HERE/'CODE_REVIEW.json'
    if args.check:assert target.read_bytes()==raw,'S11 preparation binding changed'
    else:target.write_bytes(raw)
    print('PASS independent S11 source code/clock/parser/transport preparation; actualHTTP0')
if __name__=='__main__':main()

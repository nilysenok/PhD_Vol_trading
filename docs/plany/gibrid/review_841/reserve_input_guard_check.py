"""Input-authority component review; no actual arrays or opaque ledger decoding."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import argparse,json,socket
from . import reserve_input_guard_default as D,reserve_input_guard_mutations as G,reserve_input_guard_lineage as L
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[3];DOC=HERE.parent/'prospective_841'
FILES=[REPO/'models_v2/gl3v/gibrid'/n for n in ('options_guard841.py','options_lineage841.py')]+[DOC/'INPUT_AUTHORITY_PLAN.md']
OWN=['reserve_input_guard_check.py','reserve_input_guard_default.py','reserve_input_guard_lineage.py','reserve_input_guard_mutations.py','reserve_input_guard_DEFAULT_AUTH.json']
def sha(p):return sha256(p.read_bytes()).hexdigest()
def check():
    with patch.object(socket,'socket',side_effect=AssertionError('network forbidden')):
        tests={n:m.check() for n,m in [('default',D),('guard',G),('lineage',L)]}
    return dict(passed=True,preparation_only=True,review_version=2,historical_v1_proof_sha256=sha(HERE/'reserve_input_guard_PREPARATION_v1.json'),historical_v1_commit='668069808765004fb0bba191b9e3977c518c066e',component_scope='OPTIONS841_INPUT_AUTHORITY_METADATA_ONLY',actual_input_read_authorized=False,
        primary_sha256={str(p.relative_to(REPO)):sha(p) for p in FILES},review_code_sha256={n:sha(HERE/n) for n in OWN},tests=tests,
        actual_arrays=0,actual_source_API_value_loads=0,JSONL_rows_decoded=0,source_model_admission=False,predictor_admission=False,final_admission=False,
        process_caller_implementation_review_separate=True)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    result=check();raw=(json.dumps(result,sort_keys=True,indent=2)+'\n').encode();target=HERE/'reserve_input_guard_PREPARATION.json'
    if args.check:assert target.read_bytes()==raw,'input authority component changed'
    else:target.write_bytes(raw)
    print('PASS independent 841 input-authority metadata guards; actual arrays/API-values/JSONL0')
if __name__=='__main__':main()

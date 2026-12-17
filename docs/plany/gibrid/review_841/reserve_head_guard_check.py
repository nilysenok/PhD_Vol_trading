"""Independent HEAD841 metadata authority component, no input/label decoding."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import argparse,json,socket
from . import reserve_head_guard_default as D,reserve_head_guard_mutations as M
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[3]
OWN=('reserve_head_guard_default.py','reserve_head_guard_mutations.py','reserve_head_guard_check.py','reserve_head_guard_DEFAULT_AUTH.json')
def sha(p):return sha256(p.read_bytes()).hexdigest()
def check():
    with patch.object(socket,'socket',side_effect=AssertionError('network forbidden')):tests=dict(default=D.check(),mutations=M.check())
    return dict(passed=True,preparation_only=True,component='OPTIONS841_HEAD_METADATA_AUTHORITY_ONLY',
        primary_guard_sha256=sha(REPO/'models_v2/gl3v/gibrid/options_head_guard841.py'),reference_sha256={n:sha(HERE/n) for n in OWN},tests=tests,
        actual_input_arrays=0,actual_labels=0,actual_HEAD_fit_authorized=False,actual_minimizer_certificate=False,actual_current_Y_allowed=False,quality_allowed=False,final_admission=False,
        caller_implementation_review_separate=True)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    result=check();raw=(json.dumps(result,sort_keys=True,indent=2)+'\n').encode();target=HERE/'reserve_head_guard_PREPARATION.json'
    if args.check:assert target.read_bytes()==raw,'HEAD authority component changed'
    else:target.write_bytes(raw)
    print('PASS independent841 HEAD metadata guard; actual input/labels/fit0')
if __name__=='__main__':main()

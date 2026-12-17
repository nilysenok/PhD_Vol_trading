"""Independent QUALITY841 literal metric/decision component; invented inputs."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import argparse,json,socket
from . import reserve_synthetic as S,reserve_parity as P
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[3];DOC=HERE.parent/'prospective_841'
OWN=('reserve_reference.py','reserve_synthetic.py','reserve_parity.py','reserve_check.py')
def sha(path):return sha256(path.read_bytes()).hexdigest()
def check():
    primary=REPO/'models_v2/gl3v/gibrid/options_quality_math841.py'
    assert sha(primary)=='7b1ecac00c4387af6dadbc1c2cde40075b6c05a9c5cb52bb2265c2f043b023a5'
    with patch.object(socket,'socket',side_effect=AssertionError('network forbidden')):
        tests=dict(literal=S.check(),primary_comparison=P.check())
    return dict(passed=True,preparation_only=True,component='OPTIONS841_LITERAL_QUALITY_MATH_ONLY',
        primary_math_sha256=sha(primary),reference_sha256={n:sha(HERE/n) for n in OWN},
        protocol_sha256={str(p.relative_to(REPO)):sha(p) for p in (DOC/'HEAD.md',HERE.parent/'kartochki/K844_krug841.md')},
        tests=tests,rules=24,competitors=22,planned_ledger=1296,counter_before=227246,counter_after_if_full_release=228542,counter_updated=False,
        actual_source_reads=0,actual_HEAD_arrays=0,actual_Y_reads=0,actual_quality_evaluations=0,actual_quality_release_authorized=False,head_fit_authorized=False,final_admission=False,
        integrated_guard_caller_review_separate=True)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    result=check();raw=(json.dumps(result,sort_keys=True,indent=2)+'\n').encode();target=HERE/'reserve_PREPARATION.json'
    if args.check:assert target.read_bytes()==raw,'QUALITY math component changed'
    else:target.write_bytes(raw)
    print('PASS independent QUALITY841 literal24/22/M17/1296pure/6decisions; actualdata0')
if __name__=='__main__':main()

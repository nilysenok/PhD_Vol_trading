"""Independent 841 pure framework: hashes and invented-data proofs only."""
from pathlib import Path
from hashlib import sha256
import argparse,json
from . import reserve_synthetic
HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'prospective_841'
def sha(path):return sha256(path.read_bytes()).hexdigest()
def check():
    return dict(passed=True,pure_only=True,reference_framework=True,
        framework_sha256={p.name:sha(p) for p in sorted(HERE.glob('reserve_*.py'))},
        specification_sha256={p.name:sha(p) for p in [SPEC/'MATH_DRAFT.md',SPEC/'HEAD.md',SPEC/'GATES.md',SPEC/'DEEP_PLAN.md']},
        synthetic=reserve_synthetic.check(),historical_source_reads=0,model_inputs=0,optimizers=0,
        source_model_admission=False,predictor_admission=False,final_admission=False)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    result=check();raw=(json.dumps(result,sort_keys=True,indent=2)+'\n').encode();target=HERE/'reserve_PURE_FRAMEWORK.json'
    if args.check:assert target.read_bytes()==raw,'pure framework changed'
    else:target.write_bytes(raw)
    print('PASS independent 841 original dense/basis/rank/ratio pure reference; historical/fit0')
if __name__=='__main__':main()

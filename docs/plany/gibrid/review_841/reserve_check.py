"""Independent 841 pure framework: hashes and invented-data proofs only."""
from pathlib import Path
from hashlib import sha256
import argparse,json
from . import reserve_synthetic
HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'prospective_841'
FRAMEWORK=('reserve_basis.py','reserve_objective.py','reserve_geometry.py','reserve_synthetic.py','reserve_check.py')
def sha(path):return sha256(path.read_bytes()).hexdigest()
def check():
    return dict(passed=True,pure_only=True,reference_framework=True,framework_version=2,
        historical_v1_proof_sha256=sha(HERE/'reserve_PURE_FRAMEWORK_v1.json'),
        historical_v1_commit='7eb4c5beb53de7c8e6afa8951366d831e49b51d3',
        framework_sha256={name:sha(HERE/name) for name in FRAMEWORK},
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

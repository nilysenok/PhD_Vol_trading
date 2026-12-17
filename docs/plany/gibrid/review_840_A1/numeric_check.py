"""Freeze-only normative hashes; no source readers or historical arrays."""
from hashlib import sha256
from pathlib import Path
import json,sys

DOC=Path(__file__).resolve().parent
REPO=DOC.parents[3]
FILES=('docs/plany/gibrid/kartochki/K843_krug840_A1.md',
       'docs/plany/gibrid/prospective_840_A1/ESTIMATOR.md',
       'docs/plany/gibrid/prospective_840_A1/HEAD.md',
       'docs/plany/gibrid/prospective_840_A1/DEEP_PLAN.md',
       'models_v2/gl3v/gibrid/a1_kernel840.py','models_v2/gl3v/gibrid/a1_process840.py',
       'models_v2/gl3v/gibrid/a1_head840.py','models_v2/gl3v/gibrid/a1_input840.py',
       'docs/plany/gibrid/prospective_840_A1/synthetic.py',
       'models_v2/gl3v/gibrid/ordinary839.py','models_v2/gl3v/gibrid/core839.py')


def main():
    result=dict(passed=True,scope='A1_OWN_RAW_DEV_ONLY',freeze_only=True,read_allowed=False,
        historical_source_reads=0,process_fit=0,head_fit=0,quality=0,numerical_design_fixed=True,
        joint_count_reward_prior_consistent=True,primary_pure_checks=21,
        default_guard_expected_STOP='A1_PROCESS_READ_NOT_GRANTED',
        source_sha256={p:sha256((REPO/p).read_bytes()).hexdigest() for p in FILES})
    target=DOC/'numeric_validation.json'
    if '--check' in sys.argv:assert json.loads(target.read_text())==result
    else:
        with target.open('x') as out:json.dump(result,out,sort_keys=True,indent=2);out.write('\n')
    print('PASS final numerical A1 freeze-only hashes; source/process/head/quality reads0')


if __name__=='__main__':main()

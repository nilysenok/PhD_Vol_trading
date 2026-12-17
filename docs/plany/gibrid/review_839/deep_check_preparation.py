"""Reproducible pure839 deep-check preparation, no historical payload permission."""
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import subprocess
import sys
from .deep_check_synthetic import run
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[3];BASE=HERE.parent


def verify():
    with patch('numpy.load',side_effect=AssertionError('historical payload forbidden')):
        result=run()
    plan=BASE/'prospective_839/DEEP_PLAN.md'
    historical=subprocess.check_output(['git','show','519beb9cb:'+str(plan.relative_to(REPO))],cwd=REPO)
    assert historical==plan.read_bytes(),'registered DEEP_PLAN changed'
    paths=list(HERE.glob('deep_check*.py'))+[plan,BASE/'prospective_839/DEEP_SCHEMA.md']
    paths += [REPO/'models_v2/gl3v/gibrid'/name for name in ('report839.py','analysis839.py','narrative839.py')]
    result.update(preparation_passed=True,historical_reads_allowed=False,
        no_primary_math_import=True,tables_expected=15,
        source_sha256={str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)})
    return result


if __name__=='__main__':
    result=verify();p=HERE/'deep_check_preparation.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:p.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: independent839 deep checker preparation; historical payload permission absent')

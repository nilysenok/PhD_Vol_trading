"""Independent PROCESS/PRECONTROL caller review; static and artificial only."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import json,socket,sys
from . import guards,native,pipeline,caller,asof,policy,fresh,key_join
from models_v2.gl3v.gibrid import a1_input840 as A
HERE=Path(__file__).resolve().parent


def sha(path):return sha256(path.read_bytes()).hexdigest()
def verify():
    def no_socket(*a,**k):raise AssertionError('no network during static review')
    lock_path=A.DOC/'SOURCE_CODE_LOCK.json';lock=json.loads(lock_path.read_text())
    for relative,expected in lock['files'].items():
        path=A.REPO/relative;assert path.suffix not in ('.npz','.parquet') and sha(path)==expected
    with patch.object(socket.socket,'connect',no_socket):
        checks={name:module.run() for name,module in (('guards',guards),('native',native),('pipeline',pipeline),
            ('caller',caller),('asof',asof),('policy',policy),('fresh',fresh),('key_join',key_join))}
    snapshot=json.loads((HERE/'DEFAULT_READ_AUTH_BEFORE_PROCESS.json').read_text())
    keys_path=A.REPO/snapshot['keys_verdict']
    bindings=[keys_path,A.REPO/snapshot['keys_independent_review'],keys_path.parent/'BYTE_IDENTITY.json',
        A.ROOT/'civil_provider_dev/data/manifest.json',A.ROOT/'civil_provider_dev_review/actual_validation.json',
        A.ROOT/'civil_provider_dev_actual_support/support_validation.json']
    specs=['ESTIMATOR.md','HEAD.md','DEEP_PLAN.md','PRE_DATA_AMENDMENT.md','PRE_PROCESS_AMENDMENT_2.md']
    return dict(passed=True,preparation_only=True,scope='A1_OWN_RAW_DEV_PROCESS_PRECONTROL_STATIC_REVIEW',
        read_allowed=False,actual_source_NPZ_or_currentY_reads=0,head_fits=0,current_losses=0,
        source_code_lock_sha256=sha(lock_path),locked_files=len(lock['files']),
        spec_sha256={s:sha(A.DOC/s) for s in specs},source_binding_sha256={str(p.relative_to(A.REPO)):sha(p) for p in bindings},
        numerical_math_reference_separate=True,C_ONLY_v2_after_shared_keys_disclosed=True,
        planned_stage='process/precontrol only',keys_scope='AS_STORED_CONDITIONAL_NO_TRUE_MARKET_COMPLETENESS',
        default_false_auth_snapshot_sha256=sha(HERE/'DEFAULT_READ_AUTH_BEFORE_PROCESS.json'),
        source_model_or_final_admission=False,checks=checks)


if __name__=='__main__':
    result=verify();p=HERE/'PREPARATION.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:p.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: independent A1 PROCESS/PRECONTROL caller static review; actual data/currentY/loss0')

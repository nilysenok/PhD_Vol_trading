"""Independent static/pure QUALITY preparation; no historical numerical IO."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import argparse,json,socket
from . import synthetic,parity,loader,default_gate,guard,attempt
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
DOC=HERE.parent/'prospective_840_A1'
def sha(p):return sha256(p.read_bytes()).hexdigest()
def check():
    from models_v2.gl3v.gibrid import a1_quality_guard840 as G
    assert G.OUT==HERE.parent/'deep_840_A1/data','quality output must be separate data child'
    lock_path=DOC/'QUALITY_CALLER_CODE_LOCK.json';lock=json.loads(lock_path.read_text())
    for relative,expected in lock['files'].items():assert sha(ROOT/relative)==expected,relative
    with patch.object(socket,'socket',side_effect=AssertionError('network forbidden')):
        tests={m.__name__.rsplit('.',1)[-1]:m.check() for m in (default_gate,synthetic,parity,loader,guard,attempt)}
    return dict(passed=True,preparation_only=True,scope='A1_DEV_QUALITY_ONLY',read_allowed=False,
        quality_caller_code_lock_sha256=sha(lock_path),primary_files=lock['files'],
        base_process_lock_sha256=lock['base_process_lock_sha256'],base_head_lock_sha256=lock['base_head_lock_sha256'],
        tests=tests,actual_currentY_reads=0,actual_reference_array_reads=0,actual_quality_evaluations=0,
        network_calls=0,head_fit=False,quality=False,significance=False,final=False,
        static_review_does_not_authorize_actual_release=True)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    result=check();raw=(json.dumps(result,sort_keys=True,indent=2)+'\n').encode();target=HERE/'PREPARATION.json'
    if args.check:assert target.read_bytes()==raw,'QUALITY preparation changed'
    else:target.write_bytes(raw)
    print('PASS independent QUALITY static/pure preparation; actual currentY/ref/loss/network0')
if __name__=='__main__':main()

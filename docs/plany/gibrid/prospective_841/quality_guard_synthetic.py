"""Default QUALITYfalse and pure metadata mutations; no actual packet readers."""
import builtins
import copy
import json
from pathlib import Path
import tempfile
from unittest.mock import patch


def fail(call):
    try: call()
    except (ValueError,TypeError,KeyError): return
    raise AssertionError('EXPECTED_QUALITY_STOP')


def run():
    from models_v2.gl3v.gibrid import options_quality_guard841 as g
    original = builtins.__import__
    def deny(name,*args,**kwargs):
        if any(s in name for s in ('numpy','pandas','pyarrow','screen591',
                'options_quality_io841','options_quality_math841','options_quality_refs841','options_head_guard841')):
            raise AssertionError('QUALITY_READER_BEFORE_GRANT:'+name)
        return original(name,*args,**kwargs)
    with tempfile.TemporaryDirectory() as directory:
        false_auth=Path(directory)/'FALSE_AUTH.json'
        false_auth.write_text(json.dumps(dict(scope=g.SCOPE,read_allowed=False,quality_allowed=False,current_Y_allowed=False)))
        builtins.__import__ = deny
        try:
            from models_v2.gl3v.gibrid.options_evaluate841 import run as release
            with patch.object(g,'AUTH',false_auth):
                try: release()
                except ValueError as exc:
                    assert str(exc) == 'OPTIONS841_QUALITY_READ_NOT_GRANTED'
                else: raise AssertionError('DEFAULT_QUALITY_MUST_STOP')
        finally: builtins.__import__ = original
    auth = dict(scope=g.SCOPE,read_allowed=True,quality_allowed=True,current_Y_allowed=True,
        endpoints=['2016-12-31','2018-12-31'],counter_before=227246,planned_ledger=1296,counter_after=228542,
        **{k:False for k in ('head_fit_allowed','significance_allowed','final_allowed',
                           'test2019_allowed','OOS_allowed','closed_retrain_allowed')})
    g.auth_gate(auth)
    for field in auth:
        changed=copy.deepcopy(auth);changed[field]=not auth[field] if isinstance(auth[field],bool) else None
        fail(lambda:g.auth_gate(changed))
    permit={k:k for k in ('head_auth_sha256','head_caller_code_lock_sha256',
                         'input_manifest_sha256','input_independent_review_sha256')}
    gates=[dict(branch=tag,h=h,quarters=3 if tag=='full' else 9,total=4 if tag=='full' else 12,
        outer=True,passed=True) for tag in ('full','T2019') for h in (1,5,22)]
    proof=dict(permit,scope='OPTIONS841_HEAD_DEV_ONLY',passed=True,global_support_passed=True,
        files=54,gates=gates,primary_manifest_sha256='manifest',current_Y_reads=0,quality=0,final=0,
        **{k:True for k in ('original_Decimal40_certified','exact_native_selected_responses',
            'immutable_input_versions','all_civil_native_projection','A_ONLY_honest')})
    manifest=dict(scope='OPTIONS841_HEAD_NO_QUALITY',permit=permit,passed=True,gates=gates,
                  current_Y_reads=0,quality=0,final=0)
    g.proof_gate(proof,manifest,permit,'manifest')
    for field in proof:
        changed=copy.deepcopy(proof)
        changed[field]=False if proof[field] is True else None
        fail(lambda:g.proof_gate(changed,manifest,permit,'manifest'))
    return dict(passed=True,actual_source_reads=0,actual_HEAD_reads=0,current_Y_reads=0,quality_rows=0)


if __name__ == '__main__': print(json.dumps(run(),sort_keys=True))

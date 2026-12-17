"""Pure SAME-release gate, compressed packets and fake54 flow; actual readers0."""
import copy
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
from . import io_guard as guard,output,runner,io,block,fixtures


def fail(call):
    try:call()
    except (ValueError,KeyError,FileNotFoundError):return
    raise AssertionError('EXPECTED_STOP')


def metadata():
    values={str(guard.LOCK):'io',str(guard.PURE):'pure',
        str(guard.ROOT/'prospective_841/DEEP_PLAN.md'):'plan'}
    lock=dict(scope='OPTIONS841_FIXED_DEEP_DIAGNOSTICS_ONLY',same_quality_auth_sha256='auth',
        quality_receipt_sha256='receipt',quality_exposure_sha256='exposure')
    review=dict(passed=True,preparation_only=True,io_code_lock_sha256='io',pure_code_lock_sha256='pure',
        same_quality_auth_sha256='auth',quality_receipt_sha256='receipt',quality_exposure_sha256='exposure')
    pure=dict(passed=True,preparation_only=True,code_lock_sha256='pure')
    auth=dict(deep_allowed=True,deep_scope='OPTIONS841_FIXED_DEEP_DIAGNOSTICS_ONLY',deep_plan_sha256='plan')
    with patch.object(guard,'digest',side_effect=lambda p:values[str(p)]):
        guard.gates(lock,review,pure,auth,'auth','receipt','exposure')
        for field in review:
            bad=copy.deepcopy(review);bad[field]=False if review[field] is True else 'wrong'
            fail(lambda:guard.gates(lock,bad,pure,auth,'auth','receipt','exposure'))
        for field in auth:
            bad=copy.deepcopy(auth);bad[field]=False if auth[field] is True else 'wrong'
            fail(lambda:guard.gates(lock,review,pure,bad,'auth','receipt','exposure'))
        fail(lambda:guard.gates(lock,dict(review,actual_Y_reads=1),pure,auth,'auth','receipt','exposure'))
    keys=[f'toy_{i:02}' for i in range(54)]
    receipt=dict(scope='OPTIONS841_DEV_QUALITY_ONLY',permit={'same':'auth'},counter_before=227246,
        counter_after=228542,ledger_rows=1296,significance_computed=0,final_panels_read=0)
    exposure=[dict(key=k,ledger_rows=24,counter_after=227246+24*(i+1)) for i,k in enumerate(keys)]
    guard.receipt_gate(receipt,{'same':'auth'},exposure,keys)
    fail(lambda:guard.receipt_gate(receipt,{'same':'other'},exposure,keys))
    fail(lambda:guard.receipt_gate(receipt,{'same':'auth'},exposure[:-1],keys))
    fail(lambda:guard.receipt_gate(receipt,{'same':'auth'},list(reversed(exposure)),keys))


def packets():
    value=dict(a=np.array([np.nan,1.]),date=np.array(['2016-01-01','NaT'],'datetime64[D]'),
        mask=np.array([True,False]),moment=None)
    assert output.encode(value)==output.encode(value)
    fail(lambda:output.encode({'__array__':'reserved'}))
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'toy.npz';output.store(path,value,False)
        decoded=output.decode(path)
        for key in ('a','date','mask'):np.testing.assert_array_equal(decoded[key],value[key])
        assert decoded['moment'] is None
        output.store(path,value,True)


def flow():
    a,head,y,v=fixtures.example();result=block.analyze(a,head,y,v)
    keys=[f'toy_{i:02}' for i in range(54)]
    records={k:dict(sha256='toy') for k in keys}
    exposures={k:dict(labels_sha256='toy',forecasts_sha256={}) for k in keys}
    package=({'same_quality':'toy'},records,{}, {},exposures)
    with patch.object(runner,'preflight',side_effect=ValueError('CLOSED')):fail(lambda:runner.run())
    with tempfile.TemporaryDirectory() as directory:
        with patch.object(runner,'OUT',Path(directory)/'diagnostics'), \
             patch.object(runner,'preflight',return_value=package), \
             patch.object(io,'load',return_value=(a,head,y,v)), \
             patch.object(block,'analyze',side_effect=lambda *args:copy.deepcopy(result)), \
             patch.object(np,'load',side_effect=AssertionError('NO_ACTUAL_DECODER')),redirect_stdout(StringIO()):
            runner.run();runner.run(check=True)
            assert len(list(runner.OUT.iterdir()))==57
            fail(lambda:runner.run())
        decoded=output.decode(Path(directory)/'diagnostics'/('toy_00.npz'))
        assert 'training_residual' not in decoded['rich_projection']
        assert decoded['rich_heldout']['renormalized'] is False
        assert decoded['actual_target_dates'].dtype.kind=='M'
    return dict(passed=True,actual_source_reads=0,actual_HEAD_reads=0,actual_input_reads=0,
        actual_Y_reads=0,actual_loss_reads=0,extra_fits=0,new_forecasts=0)


def run():
    metadata();packets();return flow()


if __name__=='__main__':print(json.dumps(run(),sort_keys=True))

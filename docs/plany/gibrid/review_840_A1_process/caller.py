"""Independent fake54 caller, six gates and first-attempt preservation; raw0."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO
import json,sys
import numpy as np
from models_v2.gl3v.gibrid import a1_screen840 as S,a1_native840 as N,a1_quotes840 as P


def run():
    permit=dict(scope='A1_OWN_RAW_DEV_ONLY',endpoints=['2016-12-31','2018-12-31'],source_code_lock_sha256='1'*64,
        keys_verdict_sha256='2'*64,auth_sha256='3'*64)
    calls=[];fail_outer=False;fail_source=False
    source=ModuleType('models_v2.gl3v.gibrid.screen591')
    def get(end):
        calls.append(end)
        if fail_source:raise ValueError('SYNTHETIC_SOURCE_STOP')
        return {'endpoint':end}
    source.source=get
    def replay(frame,tag,year,records):
        blocks=[f'{y}Q{q}' for y in range(2015,year) for q in (1,2,3,4)]+[str(year)]
        for block in blocks:
            for h in (1,5,22):
                potential=block not in (['2015Q1'] if tag=='full' else ['2015Q1','2015Q2','2015Q3'])
                if fail_outer and tag=='full' and block=='2016' and h==5:potential=False
                yield f'{tag}_{block}_{h}',dict(tag=np.array(tag),block=np.array(block),h=np.array(h),potential=np.array(potential),
                    active=np.arange(9),rank=np.array([1,1]),train_s=np.arange(22),parameter_sha=np.array('4'*64),source_native_sha=np.array('5'*64))
    with TemporaryDirectory() as temp,patch.object(S,'preflight',return_value=permit),patch.object(N,'preflight',return_value=({},'6'*64)),\
        patch.object(N,'compare_frame_keys',return_value=None),patch.object(P,'replay',replay),patch.dict(sys.modules,{'models_v2.gl3v.gibrid.screen591':source}),redirect_stdout(StringIO()):
        out=Path(temp)/'good'
        with patch.object(S,'OUT',out):
            S.run(False);saved=(out/'manifest.json').read_bytes();S.run(True)
            assert (out/'manifest.json').read_bytes()==saved and len(list(out.glob('*.npz')))==54
            m=json.loads(saved);assert m['passed'] and len(m['gates'])==6
            assert sorted((r['total'],r['quarters']) for r in m['gates'])==[(4,3)]*3+[(12,9)]*3
            assert m['head_fit']==m['current_Y_reads']==m['quality']==m['final']==0
            assert calls==['2016-12-31','2018-12-31']*2
        fail_outer=True
        with patch.object(S,'OUT',Path(temp)/'failed_gate'):
            S.run(False);m=json.loads((S.OUT/'manifest.json').read_text())
            assert not m['passed'] and sum(r['passed'] for r in m['gates'])==5 and len(m['arrays'])==54
        fail_source=True;calls.clear()
        with patch.object(S,'OUT',Path(temp)/'failed_before_NPZ'):
            try:S.run(False)
            except ValueError as e:assert str(e)=='SYNTHETIC_SOURCE_STOP'
            else:raise AssertionError('source failure expected')
            assert (S.OUT/'RUN_INTENT.json').exists() and not list(S.OUT.glob('*.npz'))
            try:S.run(False)
            except ValueError as e:assert str(e)=='PRESERVE_PREVIOUS_A1_PROCESS_ATTEMPT'
            else:raise AssertionError('empty-output attempt repeated')
            assert calls==['2016-12-31']
    return dict(passed=True,fake54_and_six_precontrols=True,quarter_thresholds_3of4_9of12=True,
        outer_failure_not_admitted=True,read_only_check_deterministic=True,attempt_before_first_source=True,
        failed_before_first_NPZ_no_retry=True,actual_source_NPZ_or_currentY_reads=0)


if __name__=='__main__':print(run())

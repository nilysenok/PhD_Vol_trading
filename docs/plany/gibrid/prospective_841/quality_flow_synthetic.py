"""Fake54 complete/partial release: exposure durable before score, never real readers."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
from models_v2.gl3v.gibrid import options_evaluate841 as caller, options_quality_io841 as io
from models_v2.gl3v.gibrid import options_quality_math841 as math, screen591, pair591
from models_v2.gl3v.gibrid.a1_native840 import expected_keys


def run():
    assert len(math.RULES)==24 and len(math.REFS)==22
    assert set(math.REFS)==set(math.RULES)-{'B','S841'}
    keys=sorted(expected_keys()); heads={k:dict(actual_support=True) for k in keys}
    identity=dict(arrays={k:{} for k in keys},old840_exposure={k:{} for k in keys})
    lineage=dict(records={k:{} for k in keys})
    package=({'scope':'TOY_ONLY'},heads,identity,lineage)
    names=np.array([f'N{i}' for i in range(17)])
    s=np.arange('2015-01-05','2015-01-09',dtype='datetime64[D]');y=np.ones((4,17))
    forecasts={r:np.full(y.shape,1.5) for r in math.RULES};forecasts['S841'][:]=1.
    original=math.score; scored=[]
    def check_before_score(*args):
        rows=[json.loads(line) for line in (caller.OUT/'EXPOSURE.jsonl').read_text().splitlines()]
        assert len(rows)==len(scored)+1
        assert rows[-1]['key']==keys[len(scored)] and rows[-1]['ledger_rows']==24
        assert rows[-1]['counter_after']==227246+24*len(rows)
        scored.append(rows[-1]['key'])
        return original(*args)
    with tempfile.TemporaryDirectory() as directory:
        with patch.object(caller,'OUT',Path(directory)/'quality/data'), \
             patch.object(caller,'preflight',return_value=package), \
             patch.object(io,'load',return_value=(names,s,y,forecasts)), \
             patch.object(screen591,'source',return_value=None), \
             patch.object(pair591,'query',return_value={'t':np.zeros(y.shape,int)}), \
             patch.object(np,'load',side_effect=AssertionError('NO_REAL_ARRAY_DECODE')), redirect_stdout(StringIO()):
            with patch.object(math,'score',side_effect=check_before_score): caller.run()
            assert scored==keys
            receipt=json.loads((caller.OUT/'QUALITY_RECEIPT.json').read_text())
            assert receipt['ledger_rows']==1296 and receipt['counter_after']==228542 and receipt['passed']==6
            caller.run(check=True)
            before={p.name:sha256(p.read_bytes()).hexdigest() for p in caller.OUT.iterdir()}
            try: caller.run()
            except ValueError as exc: assert 'PRESERVE' in str(exc)
            else: raise AssertionError('EXCLUSIVE_RELEASE_REQUIRED')
            assert before=={p.name:sha256(p.read_bytes()).hexdigest() for p in caller.OUT.iterdir()}
    with tempfile.TemporaryDirectory() as directory:
        with patch.object(caller,'OUT',Path(directory)/'quality/data'), \
             patch.object(caller,'preflight',return_value=package), \
             patch.object(io,'load',return_value=(names,s,y,forecasts)), \
             patch.object(screen591,'source',return_value=None), \
             patch.object(pair591,'query',return_value={'t':np.zeros(y.shape,int)}), \
             patch.object(math,'score',side_effect=RuntimeError('SYNTHETIC_SCORE_STOP')), redirect_stdout(StringIO()):
            try: caller.run()
            except RuntimeError as exc: assert str(exc)=='SYNTHETIC_SCORE_STOP'
            else: raise AssertionError('EXPECTED_PARTIAL_STOP')
            assert set(p.name for p in caller.OUT.iterdir())=={'RUN_INTENT.json','EXPOSURE.jsonl'}
            rows=(caller.OUT/'EXPOSURE.jsonl').read_text().splitlines()
            assert len(rows)==1 and json.loads(rows[0])['counter_after']==227270
    return dict(passed=True,fake_keys=54,fake_ledger=1296,actual_source_reads=0,
                actual_HEAD_reads=0,current_Y_reads=0,actual_quality_rows=0)


if __name__=='__main__': print(json.dumps(run(),sort_keys=True))

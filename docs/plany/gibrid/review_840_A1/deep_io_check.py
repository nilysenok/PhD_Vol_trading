"""Independent fake-gate/serialization/entry tests. No scientific file decoding."""
import ast
import copy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from docs.plany.gibrid.deep_840_A1 import io_guard as gate, io, runner
from docs.plany.gibrid.deep_840_A1.output import canonical, store

REPO=Path(__file__).resolve().parents[4]
HERE=Path(__file__).resolve().parent
PACKAGE=REPO/'docs/plany/gibrid/deep_840_A1'


def rejected(fn):
    try: fn()
    except (ValueError,KeyError,FileNotFoundError): return
    raise AssertionError('EXPECTED_STOP')


def run():
    tree=ast.parse((PACKAGE/'runner.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    assert isinstance(fn.body[0],ast.Assign) and fn.body[0].value.func.id=='preflight'
    with patch.object(runner,'preflight',side_effect=ValueError('CLOSED')), \
         patch.object(np,'load',side_effect=AssertionError('FORBIDDEN_DECODE')):
        rejected(lambda:runner.run())
    keys=[f'k{i:02}' for i in range(54)]
    events=[dict(key=k,ledger_rows=20,counter_after=226166+20*(i+1)) for i,k in enumerate(keys)]
    receipt=dict(scope='A1_DEV_QUALITY_ONLY',permit={'same':'permit'},counter_before=226166,
        counter_after=227246,ledger_rows=1080,significance_computed=0,final_panels_read=0)
    permit=receipt['permit']
    gate.receipt_gate(receipt,permit,events,keys)
    for key,value in (('scope','FINAL'),('permit',{}),('counter_before',226165),
                      ('counter_after',227245),('ledger_rows',1079),('significance_computed',1),('final_panels_read',1)):
        bad=dict(receipt,**{key:value});rejected(lambda:gate.receipt_gate(bad,permit,events,keys))
    for changes in (events[:-1], list(reversed(events)), events[:1]+events[:-1]):
        rejected(lambda:gate.receipt_gate(receipt,permit,changes,keys))
    bad=copy.deepcopy(events);bad[30]['ledger_rows']=19
    rejected(lambda:gate.receipt_gate(receipt,permit,bad,keys))
    with patch.object(io,'opaque',return_value='wrong'),patch.object(np,'load',side_effect=AssertionError('NO_DECODE')):
        rejected(lambda:io.checked(Path('k.npz'),dict(file='k.npz',sha256='expected'),'k'))
    with TemporaryDirectory() as directory:
        target=Path(directory)/'intent.json'
        payload=dict(clock=np.datetime64('2016-01-02'),unknown=np.array([np.nan]),actual=False)
        first=store(target,payload,False);assert first==store(target,payload,True)
        assert sha256(target.read_bytes()).hexdigest()==first
        try: store(target,payload,False)
        except FileExistsError: pass
        else: raise AssertionError('REWRITE_ALLOWED')
        rejected(lambda:store(target,dict(actual=True),True))
    encoded=json.loads(canonical(dict(x=np.array([np.nan,np.inf,-np.inf]))))
    assert [r['kind'] for r in encoded['x']]==['NaN','inf','-inf']
    subprocess.run(['python3','-W','error','-m','docs.plany.gibrid.deep_840_A1.io_synthetic'],cwd=REPO,check=True,capture_output=True)
    print('PASS independent deep IO fake guards, counters, hash-before-decode, intent/read-only; actualarrays0')


if __name__=='__main__':run()

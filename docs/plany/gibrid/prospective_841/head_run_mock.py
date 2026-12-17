"""Full54 HEAD caller invented run/check; patched readers/core, real issue/packet."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from contextlib import ExitStack,redirect_stdout
import argparse
import io as streamio
import json
import numpy as np
from models_v2.gl3v.gibrid import options_fit_call841 as entry,options_head_io841 as reader,options_fit841 as core
from models_v2.gl3v.gibrid.a1_native840 import expected_keys


def check():
    n=30;s=np.arange(np.datetime64('2015-02-01'),np.datetime64('2015-03-03'))
    records={k:{'file':k+'.npz','sha256':'PURE'} for k in expected_keys()}
    def load(path,expected,key):
        tag,block,h=key.split('_')
        a=dict(tag=np.array(tag),block=np.array(block),h=np.array(int(h)),names=np.array(reader.NAMES),
            active=np.arange(9),policy=np.array('FULL'),rank=np.array([15,1]),take=np.arange(9),
            XA=np.ones((9,32)),Xq=np.ones((9,15)),source_u=np.ones(9),
            geometry_weights=np.ones(9),geometry_knots_valid=np.array(True),geometry_M=np.eye(15),
            s=s,civil_s=s.copy(),query_civil_index=np.arange(n))
        for prefix in ('query','civil'):
            a.update({prefix+'_LJ':np.ones((n,17)),prefix+'_z':np.zeros((n,17,3)),
                prefix+'_C':np.zeros((n,4)),prefix+'_level':np.zeros((n,15)),prefix+'_u':np.ones(n),
                prefix+'_common_ready':np.ones((n,17),bool),prefix+'_joint_ready':np.ones((n,17),bool)})
        return a
    called=[]
    def responses(arrays,take,lineage):
        called.append((str(arrays['tag']),str(arrays['block']),int(arrays['h'])))
        return {'Y':np.ones(9),'LJ':np.ones(9)}
    def fit(spec,callback,global_precontrol_passed=False):
        assert global_precontrol_passed is True; response=callback()
        assert set(response)=={'Y','LJ'}
        result=dict(policy='FULL',active=spec['active'],fitted={r:True for r in ('A','L','S')},parameters={})
        for r,width in (('A',5),('L',20),('S',21)):
            shared=np.zeros(width)
            if r=='S':shared[-1]=.1
            result['parameters'][r]=dict(private=np.zeros((17,3)),shared=shared,
                beta_decimal=np.array(['0E+0']),certificate={'original_certificate':True})
        return result
    with TemporaryDirectory() as folder,ExitStack() as stack,redirect_stdout(streamio.StringIO()):
        out=Path(folder)/'heads'
        stack.enter_context(patch.object(entry,'OUT',out))
        stack.enter_context(patch.object(entry,'INPUT',Path(folder)/'no_actual_inputs'))
        stack.enter_context(patch.object(entry,'preflight',lambda _:({'scope':'PURE_HEAD'},records,{})))
        stack.enter_context(patch.object(reader,'load',load));stack.enter_context(patch.object(reader,'responses',responses))
        stack.enter_context(patch.object(core,'fit',fit))
        entry.run();manifest=json.loads((out/'manifest.json').read_text())
        assert len(manifest['arrays'])==54 and manifest['passed'] and len(manifest['gates'])==6
        assert len(called)==54 and set(called)=={(k.split('_')[0],k.split('_')[1],int(k.split('_')[2])) for k in records}
        before={p.name:p.read_bytes() for p in out.iterdir()};entry.run(True)
        assert before=={p.name:p.read_bytes() for p in out.iterdir()}
        try:entry.run()
        except ValueError as exc:assert 'PRESERVE' in str(exc)
        else:raise AssertionError('head rerun overwritten')
    print('PASS 841 invented full54 caller/response once/6support/read-only bytes/prior attempt preserved; actual readers 0')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true',required=True)
    parser.parse_args();check()

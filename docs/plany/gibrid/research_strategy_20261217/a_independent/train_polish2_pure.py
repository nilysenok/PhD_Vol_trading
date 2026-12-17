"""POLISH2 direct refinement and thirteen-job routing, all invented inputs."""
from argparse import Namespace
import copy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from . import train_allcuts_polish2 as caller
from . import train_expand_source,train_source,train_polish2
from .train_firstcut import encode
from .train_polish_pure import OPTIONS


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
    return sha256(path.read_bytes()).hexdigest()


def routing(root,fail=False):
    config=json.loads((caller.base.REPO/'docs/plany/gibrid/prospective_842/CONFIG842_CENTERED1.json').read_text())
    expected=caller.scopes();prefixes={};records={};scopes=[]
    for (tag,block),cut in expected.items():
        key='fake_'+str(cut);prefix=SimpleNamespace(status='READY',cut=cut,past_digest='past_'+str(cut),location=np.zeros(17),pi=np.full((17,7),.8))
        prefixes[cut]=prefix;p=root/'old'/(key+'.json')
        sha=put(p,dict(cut=cut,past_digest=prefix.past_digest,location=prefix.location.tolist(),pi=prefix.pi.tolist(),result=dict(passed=True)))
        records[key]=dict(path=str(p),sha256=sha);scopes.append(dict(tag=tag,block=block,prefix_key=key))
    receipt=root/'old'/'TRAIN_RECEIPT.json';sha=put(receipt,dict(completed=True,independent_training_performed=True,prefixes=records,
          delivery_keys=[f"{r['tag']}_{r['block']}_{h}" for r in scopes for h in (1,5,22)],scopes=scopes,fit_receipt_sha256='old_authority'))
    args=Namespace(root_authorized=True,workers=3,per_cut_seconds=10.,old_receipt=str(receipt),old_sha256=sha,out=str(root/'out'))
    calls=[]
    class Process:
        def __init__(self,target,args):self.args=args;self.exitcode=None
        def start(self):
            prefix,old,config,out=self.args;calls.append(prefix.cut);out=Path(out)
            assert old==dict(passed=True) and config['options']['gtol']==1e-10
            okay=not fail or len(calls)!=1
            caller.store(out/'TRAIN_RESULT.json',dict(result=dict(passed=okay)));caller.store(out/'DONE.json',dict(passed=okay));self.exitcode=0
        def is_alive(self):return False
        def join(self,timeout=None):pass
    def git(command,**kwargs):return (caller.base.REPO/command[2].split(':',1)[1]).read_bytes()
    with patch.object(caller.base,'preflight',return_value=(config,{})),patch.object(caller.subprocess,'check_output',side_effect=git),\
         patch.object(train_expand_source,'load',return_value=object()) as reader,\
         patch.object(train_source,'prepare',side_effect=lambda _,cut:prefixes[int(cut.astype('int64'))]),\
         patch.object(caller.mp,'get_context',return_value=SimpleNamespace(Process=Process)):
        status=caller.run(args);reader.assert_called_once_with(True)
    if fail:
        assert status==1 and len(calls)==3 and (root/'out'/'STOP.json').exists()
    else:
        value=json.loads((root/'out'/'TRAIN_RECEIPT.json').read_text())
        assert status==0 and len(calls)==len(set(calls))==13 and value['completed'] and not value['passed']
        assert value['optimization_gtol']==1e-10 and len(value['delivery_keys'])==54


def main():
    with patch.object(caller.base,'preflight') as preflight:
        try:caller.run(Namespace(root_authorized=False))
        except PermissionError:pass
        else:raise AssertionError('POLISH2 default permission accepted')
        preflight.assert_not_called()
    from .gradient_reference import fixture
    from .train_pure import batches
    from .train_solver import fit
    from .train_polish import polish
    outcomes=[]
    for n,seed in ((1,1931),(3,9921)):
        _,c,logs,known=fixture(n,8,seed);known[0]=True
        c=np.array([logs[:,i][known[:,i]].mean() for i in range(n)]);data=batches(logs,known)
        old=polish(fit(data,c,0,8,1.,OPTIONS),c,data,1.,dict(OPTIONS,gtol=1e-9));assert old['passed']
        stored=json.loads(json.dumps(encode(old)));before=copy.deepcopy(stored)
        result=train_polish2.polish(stored,c,data,1.,dict(OPTIONS,gtol=1e-10));assert result['passed'],result
        assert stored==before
        for label in ('diagonal','full'):
            assert result[label]['free_gradient_inf']<=1e-10 and result[label]['iterations']<=2000
            np.testing.assert_array_equal(result[label]['original_phase']['theta'],old[label]['theta'])
        outcomes.append(dict(names=n,Dnorm=result['diagonal']['free_gradient_inf'],Jnorm=result['full']['free_gradient_inf']))
    exhausted=dict(passed=True,diagonal=dict(passed=True,free_gradient_inf=5e-10,iterations=2000,theta=[0.]*6),
                   full=dict(passed=True,free_gradient_inf=5e-10,iterations=2000,theta=[0.]*6))
    with patch.object(train_polish2,'refine') as solver:
        stopped=train_polish2.polish(exhausted,np.zeros(1),(),1.,dict(OPTIONS,gtol=1e-10))
        assert not stopped['passed'] and stopped['diagonal']['status']=='POLISH2_NO_REMAINING_BUDGET'
        solver.assert_not_called()
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);routing(root/'pass');routing(root/'fail',fail=True)
    print(dict(passed=True,outcomes=outcomes,one_source_projection=True,thirteen_direct_own_prefix_refinements=True,
          primary_theta_input=False,default_before_reads=True,actual_source_reads=0,actual_model_fits=0))


if __name__=='__main__':main()

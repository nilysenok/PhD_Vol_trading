"""Independent fake-only FIT caller audit; no raw/model/label decoder or solver."""
import copy
import json
import math
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
from .adapter842_check import Packet
from models_v2.gl3v.gibrid.dynamic_joint_a import run842_fit as runner
from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842 import frame,keys


class Source:
    def __init__(self,end,bad=False):self.endpoint=keys.day(np.datetime64(end));self.bad=bad
    def marks(self,d,strict=False):
        assert d<=self.endpoint
        if (d+3)%7>=5:return ()
        return tuple(frame.Mark(d,i,'ZERO_DOMAIN_FAILURE' if self.bad and i==0 and d==int(keys.START.astype(int))
                     else 'KNOWN_IRAO_INVALID' if (d,i)==keys.INVALID_KEY else 'POSITIVE',
                     0. if self.bad and i==0 and d==int(keys.START.astype(int)) else math.exp(i/17+(d%11)/100))
                     for i in range(17))


def run():
    with patch.object(runner,'preflight',side_effect=AssertionError('preflight before GO')):
        try:runner.run()
        except PermissionError:pass
        else:raise AssertionError('default actual entry accepted')
    config=json.loads(runner.CONFIG.read_text())
    # Fake git supplies exact code bytes; preflight hashes only code/docs, not raw.
    def git(args,**kwargs):return (runner.REPO/args[2].removeprefix('HEAD:')).read_bytes()
    with patch.object(runner.subprocess,'check_output',git):
        checked,config_sha,code_sha=runner.preflight()
    assert checked==config
    original_text=Path.read_text
    for kind in ('tau','options','scope','runtime'):
        bad=copy.deepcopy(config)
        if kind=='tau':bad['tau']=2.
        elif kind=='options':bad['options']['gtol']=1e-5
        elif kind=='scope':bad['source_endpoints']['T2019']='2019-12-31'
        else:bad['runtime_sha256'][next(iter(bad['runtime_sha256']))]='0'*64
        def text(path,*args,**kwargs):
            return json.dumps(bad) if path==runner.CONFIG else original_text(path,*args,**kwargs)
        with patch.object(Path,'read_text',text),patch.object(runner.subprocess,'check_output',git):
            try:runner.preflight()
            except ValueError:pass
            else:raise AssertionError('changed config/runtime scope accepted')
    schedule=keys.schedule()
    metadata={key:keys.native(Packet(names=keys.NAMES,query_s=np.arange(info['cut'],info['cut']+22)),key)
              for key,info in schedule.items()}
    with tempfile.TemporaryDirectory() as temp:
        out=Path(temp)/'complete';calls=[]
        def solve(prepared,start,cut,tau,options):
            assert (out/'POTENTIAL54.json').exists() and tau==1. and options==config['options']
            potential=json.loads((out/'POTENTIAL54.json').read_text())
            assert potential['passed'] and len(potential['deliveries'])==54 and all(x['passed'] for x in potential['gates'])
            calls.append(cut);return dict(status='CONVERGED',passed=True,synthetic_stub=True)
        assert runner.execute(config,out,config_sha,code_sha,Source,metadata.__getitem__,solve)==0
        receipt=json.loads((out/'FIT_RECEIPT.json').read_text())
        assert len(calls)==13 and len(receipt['scopes'])==18 and receipt['delivery_keys']==54
        assert receipt['independent_ACTUALTRAIN_required'] and not receipt['independent_ACTUALTRAIN_passed']
        assert receipt['forecasts_emitted']==receipt['current_Y_reads']==0 and not receipt['quality']
        try:runner.execute(config,out,config_sha,code_sha,lambda *a:(_ for _ in ()).throw(AssertionError('overwrite')),None,None)
        except FileExistsError:pass
        else:raise AssertionError('prior output overwritten')
        failed=Path(temp)/'failed';count=[]
        def stop(*args):count.append(1);return dict(status='MAXITER',passed=False)
        assert runner.execute(config,failed,config_sha,code_sha,Source,metadata.__getitem__,stop)==1
        assert len(count)==1 and (failed/'STOP.json').exists() and not (failed/'FIT_RECEIPT.json').exists()
        source_failed=Path(temp)/'source_failed'
        with patch.object(runner,'print',create=True):
            assert runner.execute(config,source_failed,config_sha,code_sha,lambda end:Source(end,True),
                                  metadata.__getitem__,lambda *a:(_ for _ in ()).throw(AssertionError('fit on bad source')))==1
        assert (source_failed/'POTENTIAL54.json').exists() and not (source_failed/'fits').exists()
    return dict(passed=True,fake_only=True,actual_source_reads=0,actual_model_fits=0,
                cache_calls=13,scope_records=18,delivery_keys=54,TRAIN_repro_not_claimed=True)


if __name__=='__main__':print(run())

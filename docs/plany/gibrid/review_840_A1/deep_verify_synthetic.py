"""Pure verifier helper/entry fixtures. No actual diagnostic or label decoding."""
from contextlib import redirect_stdout
from io import StringIO
import json
from unittest.mock import patch
import numpy as np
from .deep_verify_losses import weights,contrast
from .deep_verify_science import source,components
from . import deep_verify_registry as registry
from . import deep_verify_run as driver
from docs.plany.gibrid.deep_840_A1 import synthetic as producer
from docs.plany.gibrid.deep_840_A1_stable_math.block import analyze_block
from docs.plany.gibrid.deep_840_A1.output import canonical


def toy(q,h,y,v):
    original=analyze_block(q,h,y,v)
    out=json.loads(canonical(original))
    source(out,q);components(out,q,h)
    ok,w=weights(y);s=np.broadcast_to(q['s'][:,None],y.shape)
    for label,j,k in (('SH',2,1),('SK',2,3),('CLJ',0,None)):
        base=q['query_LJ'] if k is None else h['forecasts'][k]
        _,_,_,gain=contrast(out['contrasts'][label],y,h['forecasts'][j],base,ok,w,s.astype(str),v.astype(str))
        registry.records(out['contrasts'][label],str(q['tag']),q['names'],s.astype(str),v.astype(str),ok,gain,int(q['h']))
    return original


def run():
    with patch.object(producer,'analyze_block',side_effect=toy):producer.toy_block(producer.kernel())
    with patch.object(driver,'gate',side_effect=ValueError('CLOSED')), \
         patch.object(np,'load',side_effect=AssertionError('FORBIDDEN_ARRAY_READER')):
        try:driver.run()
        except ValueError as exc:assert str(exc)=='CLOSED'
        else:raise AssertionError('GATE_BYPASSED')
    summary=dict(blocks=54,cross_h_loss_pooled=False,cross_h_independence_claimed=False,
        fits=0,new_forecasts=0,source_model_admission=False,final_admission=False,
        transfer=[],concentration=[],target_episodes={k:[] for k in ('SH','SK','CLJ')})
    assert registry.verify(summary,registry.empty(),[],[])==0
    print(json.dumps(dict(passed=True,actual_source_reads=0,actual_HEAD_reads=0,
        actual_Y_reads=0,actual_loss_reads=0,model_fits=0,new_forecasts=0),sort_keys=True))


if __name__=='__main__':run()

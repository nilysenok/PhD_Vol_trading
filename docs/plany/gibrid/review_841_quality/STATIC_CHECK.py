"""Independent integrated QUALITY entry/IO ordering fixtures; invented only."""
from hashlib import sha256
from pathlib import Path
import subprocess
from unittest.mock import patch
import numpy as np
from models_v2.gl3v.gibrid import options_quality_io841 as io,options_quality_math841 as math
from models_v2.gl3v.gibrid import a1_quality_io840 as old

R=Path(__file__).resolve().parents[4]


def rejected(fn):
    try:fn()
    except (ValueError,AssertionError):return
    raise AssertionError('EXPECTED_QUALITY_STOP')


def bootstrap():
    code="""import builtins,json,tempfile
from pathlib import Path
original=builtins.__import__
def deny(name,*a,**k):
 if any(s in name for s in ('numpy','pandas','pyarrow','options_quality_io841','options_quality_math841','screen591')):raise AssertionError('BEFORE_QUALITY_PURPOSE:'+name)
 return original(name,*a,**k)
builtins.__import__=deny
from models_v2.gl3v.gibrid import options_evaluate841 as c,options_quality_guard841 as g
with tempfile.TemporaryDirectory() as t:
 g.AUTH=Path(t)/'false.json';g.AUTH.write_text(json.dumps({'scope':g.SCOPE,'read_allowed':False,'quality_allowed':False,'current_Y_allowed':False}))
 c.OUT=Path(t)/'not_created'
 try:c.run()
 except ValueError as e:assert str(e)=='OPTIONS841_QUALITY_READ_NOT_GRANTED'
 else:raise AssertionError('QUALITY_PERMISSION_BYPASS')
 assert not c.OUT.exists()
"""
    subprocess.run(['python3','-W','error','-c',code],cwd=R,check=True,capture_output=True)


def loader():
    assert len(math.RULES)==24 and len(math.REFS)==22
    assert set(math.REFS)==set(math.RULES)-{'B','S841'}
    assert not any(rule.endswith('V') for rule in math.RULES)
    names=np.array([f'N{i}' for i in range(17)]);s=np.array(['2015-01-05','2015-01-06'],dtype='datetime64[D]')
    y=np.ones((2,17));y[0,0]=0;y[1,1]=np.nan
    class Archive:
        def __init__(self,fields):self.fields=fields
        def __enter__(self):return self
        def __exit__(self,*_):return False
        def __getitem__(self,key):assert key in self.fields;return self.fields[key]
    for h in (1,5,22):
        key=f'full_2015Q1_{h}';end=np.datetime64('2015-03-31')
        base={r:np.full(y.shape,h+i/100) for i,r in enumerate(math.RULES[:20])}
        exposure=dict(labels_sha256=io.values_hash(y),rules=list(base),forecasts_sha256={r:io.values_hash(a) for r,a in base.items()})
        native=dict(tag=np.array('full'),block=np.array('2015Q1'),h=np.array(h),s=s,names=names,Y=y,
            L_J=base['L_J'],v=np.broadcast_to(s[:,None]+h,y.shape),end=end)
        current=dict(tag=np.array('full'),block=np.array('2015Q1'),h=np.array(h),s=s,names=names,
            query_LJ=base['L_J'],end=end,rules=np.array(math.RULES[-4:]),
            forecasts=np.array([base['L_J']*(1+i/100) for i in range(4)]))
        reference={'840':dict(path='old840.npz',file='old840.npz',sha256='same')}
        head=dict(file=key+'.npz',sha256='same');lineage={'civil_native':dict(path='native.npz',sha256='same')}
        with patch.object(io,'opaque',return_value='wrong'),patch.object(old,'load') as prior,patch.object(np,'load') as arrays:
            rejected(lambda:io.load(key,reference,head,lineage,exposure));assert not prior.called and not arrays.called
        def legacy(*_):return names,s,y,dict(base)
        def array(path,**_):return Archive(native if Path(path).name=='native.npz' else current)
        with patch.object(io,'opaque',return_value='same'),patch.object(old,'load',side_effect=legacy),patch.object(np,'load',side_effect=array):
            n,axis,target,predictions=io.load(key,reference,head,lineage,exposure)
            assert tuple(predictions)==math.RULES;np.testing.assert_array_equal(target,y)
            for r in math.RULES[:20]:np.testing.assert_array_equal(predictions[r],base[r])
            wrong=dict(exposure,labels_sha256='wrong');rejected(lambda:io.load(key,reference,head,lineage,wrong))
            current['h']=np.array(99);rejected(lambda:io.load(key,reference,head,lineage,exposure));current['h']=np.array(h)
            native['v']=np.broadcast_to(s[:,None],y.shape);rejected(lambda:io.load(key,reference,head,lineage,exposure))


def exposure_sync():
    import os
    from docs.plany.gibrid.prospective_841 import quality_flow_synthetic as flow
    original=math.score;state={'sync':0,'score':0}
    def synced(_):state['sync']+=1
    def scored(*a,**k):
        n=state['score']
        assert state['sync']==(n+1 if n<54 else 54)
        state['score']+=1
        return original(*a,**k)
    with patch.object(os,'fsync',side_effect=synced),patch.object(math,'score',side_effect=scored):
        result=flow.run()
    assert result['passed'] and state=={'sync':55,'score':108}


if __name__=='__main__':
    bootstrap();loader();exposure_sync()
    print('PASS fresh QUALITY denial,24/22rules/noV-suffix,allhash-beforedecode,3h/nativeclock/old20 identity; actual0')

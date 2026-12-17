"""Fake routing only: first accepted point carried once, remaining12 polished."""
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
from models_v2.gl3v.gibrid.dynamic_joint_a import run842_fit_carry as r,run842_forecast_polish as forecast
from models_v2.gl3v.gibrid.dynamic_joint_a.run842_fit import store,digest
from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.synthetic import fake,Packet
from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.frame import SourceFrame
from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.keys import schedule,native
from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.plan import prepare


def run():
    for runner in (r.run,forecast.run):
        try:runner()
        except PermissionError:pass
        else:raise AssertionError('default source permission')
    frame=fake();ends={'full':'2016-12-31','T2019':'2018-12-31'}
    sources={tag:SourceFrame(frame[frame.date<=end],end) for tag,end in ends.items()}
    natives={k:native(Packet(np.arange(v['cut'],v['end']+np.timedelta64(1,'D'))[:30]),k) for k,v in schedule().items()}
    plan=prepare(sources,natives,'a'*64,'b'*64);prefixes=sorted(plan.prefixes.values(),key=lambda p:p.cut);first=prefixes[0]
    result=dict(status='COMPLETED',passed=True,diagonal=dict(gradient=np.zeros(222),iterations=400),
                full=dict(gradient=np.zeros(222),iterations=390),selected='FULL',synthetic_stub=True)
    opts=dict(gtol=1e-9,maxiter=2000)
    with tempfile.TemporaryDirectory() as temp:
        temp=Path(temp);path=temp/'accepted.json'
        store(path,dict(prefix_key=first.cache_key,config_sha256='a'*64,code_digest='b'*64,
            prefix={k:getattr(first,k) for k in r.FIELDS},result=result))
        c=dict(output=str(temp/'output'),first_fit=dict(path=str(path),sha256=digest(path)),
               first_receipt=dict(sha256='e'*64),source_endpoints=ends)
        receipt=dict(config_sha256='a'*64,code_digest='b'*64,scopes=[dict(prefix_key=first.cache_key)])
        called=[];carried=[]
        def polisher(*args):called.append(1);return dict(passed=True,synthetic_stub=True)
        def executor(config,cfg,code,old,load,load_native,all_cuts,operation):
            assert all_cuts;Path(config['output']).mkdir();store(Path(config['output'])/'RUN_INTENT.json',{'fake':True})
            for end in ends.values():load(end)
            for p in prefixes:
                value=operation({'old_fake':True},p.prepared,1.,opts);carried.append(value.get('carried_first',False))
            return 0
        with patch.object(r,'preflight',return_value=(c,'c'*64,'d'*64,{},receipt)),patch.object(r,'endpoint_certificate'),patch.object(r.base,'execute',side_effect=executor),patch.object(r.base,'polish',side_effect=polisher),patch('models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.readers.source',side_effect=lambda end,**k:sources[next(t for t,e in ends.items() if e==end)]):
            assert r.run(True)==0
        assert sum(carried)==1 and len(called)==12
        with patch.object(r,'endpoint_certificate'):
            bad=dict(result);bad['full']=dict(result['full'],gradient=np.full(222,2e-9))
            try:r.carry_endpoint({'prefix':{k:getattr(first,k) for k in r.FIELDS},'result':bad},first,first.prepared,1.,opts,{})
            except ValueError:pass
            else:raise AssertionError('loose original gradient was carried')
    print('PASS FAKE: carry FIRST once,12 polish calls,new provenance/strict gradient/defaultdeny; actual reads/fits/forecasts0')


if __name__=='__main__':run()

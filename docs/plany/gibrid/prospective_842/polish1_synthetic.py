"""Pure fake POLISH1 caller/protocol fixtures, no actual endpoint decoding."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from models_v2.gl3v.gibrid.dynamic_joint_a import run842_fit_polish as r
from models_v2.gl3v.gibrid.dynamic_joint_a.run842_fit import store,digest
from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.synthetic import fake,Packet
from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.frame import SourceFrame
from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.keys import schedule,native
from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.plan import prepare


def run():
    try:r.run()
    except PermissionError:pass
    else:raise AssertionError('default actual read permitted')
    options=dict(gtol=1e-9,maxiter=2000,xrtol=0.,c1=1e-4,c2=.9,certificate_atol=2e-9,certificate_rtol=2e-9)
    grad=np.full(222,1e-10);d=np.zeros(222);f=d.copy();f[0]=1
    point=lambda x,it:dict(theta=x,gradient=grad,J=2-float(x[0]),iterations=it,objective_calls=it+5,passed=True)
    previous=dict(diagonal=point(d,317),full=point(f,308),location=np.zeros(17),spectral={'old_full_start':'OLD_D'})
    calls=[]
    def refiner(p,free,c,data,tau,opts):
        calls.append((p['iterations'],len(free),opts['maxiter']-p['iterations']))
        return dict(p,status='CONVERGED',original_certificate_equal=True)
    with patch.object(r,'endpoint_certificate'),patch('models_v2.gl3v.gibrid.dynamic_joint_a.optimizer_start.location',return_value=np.zeros(17)),patch('models_v2.gl3v.gibrid.dynamic_joint_a.gradient.evaluate',side_effect=lambda x,*a:dict(J=2-float(x[0]),gradient=grad,mean=np.zeros(18),covariance=np.eye(18))):
        result=r.polish(previous,SimpleNamespace(batches=[SimpleNamespace(day=12345)]),1.,options,refiner)
    assert result['passed'] and result['selected']=='FULL' and calls==[(317,204,1683),(308,222,1692)]
    assert result['diagonal']['terminal_day']==12345 and result['full']['terminal_covariance'].shape==(18,18)
    assert previous['spectral']==result['spectral'] and result['original_full_start_preserved']
    frame=fake();ends={'full':'2016-12-31','T2019':'2018-12-31'}
    sources={tag:SourceFrame(frame[frame.date<=end],end) for tag,end in ends.items()}
    natives={k:native(Packet(np.arange(v['cut'],v['end']+np.timedelta64(1,'D'))[:30]),k) for k,v in schedule().items()}
    plan=prepare(sources,natives,'a'*64,'b'*64)
    with tempfile.TemporaryDirectory() as temp:
        oldroot=Path(temp)/'old';oldroot.mkdir();scopes=[]
        for row in plan.scopes:
            p=plan.prefixes[row['prefix_key']];path=oldroot/(row['prefix_key']+'.json')
            if not path.exists():store(path,dict(prefix_key=row['prefix_key'],config_sha256='a'*64,code_digest='b'*64,source_endpoints=ends,prefix={k:getattr(p,k) for k in ('cut','start','past_digest','counts','active','location','pi','key_counts','civil_counts')},result={'fake_old':True}))
            scopes.append(dict(row,fit=dict(path=path.name,sha256=digest(path))))
        c=dict(scope='FAKE_POLISH1',source_endpoints=ends,first_output=str(Path(temp)/'first'),output=str(Path(temp)/'all'),
               old_fit_root=str(oldroot),old_fit_receipt_sha256='e'*64,tau=1.,options=options)
        solved=[]
        def polisher(*args):solved.append(1);return dict(status='COMPLETED',passed=True,synthetic_stub=True)
        load=lambda end:sources[next(k for k,v in ends.items() if v==end)]
        assert r.execute(c,'c'*64,'d'*64,dict(scopes=scopes,config_sha256='a'*64,code_digest='b'*64),load,natives.__getitem__,polisher=polisher)==0
        receipt=json.loads((Path(c['first_output'])/'FIRST_POLISH_RECEIPT.json').read_text())
        assert len(solved)==1 and len(receipt['scopes'])==2 and receipt['delivery_keys']==6 and receipt['first_test_only']
        solved.clear()
        assert r.execute(c,'c'*64,'d'*64,dict(scopes=scopes,config_sha256='a'*64,code_digest='b'*64),load,natives.__getitem__,True,polisher)==0
        receipt=json.loads((Path(c['output'])/'FIT_RECEIPT.json').read_text())
        assert len(solved)==13 and len(receipt['scopes'])==18 and receipt['delivery_keys']==54
        try:r.execute(c,'c'*64,'d'*64,dict(scopes=scopes,config_sha256='a'*64,code_digest='b'*64),load,natives.__getitem__,True,polisher)
        except FileExistsError:pass
        else:raise AssertionError('old output overwritten')
    print('PASS FAKE POLISH1: both endpoints,remaining totalbudget,old FULL start,first1/2/6 andfull13/18/54; actualsource/fit0')


if __name__=='__main__':run()

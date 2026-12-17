"""Invented metadata and prefixes only; no source reader or optimizer calls."""
from argparse import Namespace
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
from . import train_allcuts as caller
from . import train_expand_source as source
from . import train_source


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))
    return sha256(path.read_bytes()).hexdigest()


def exercise(directory,fail=False,bad_parity=False):
    config=json.loads((caller.base.REPO/'docs/plany/gibrid/prospective_842/CONFIG842_CENTERED1.json').read_text())
    policy=caller.base.REPO/'docs/plany/gibrid/prospective_842/CONFIG842_POLISH1.json'
    expected=caller.scopes();prefixes={};rows=[]
    for (tag,block),cut in expected.items():
        key='fake_'+str(cut)
        prefixes[cut]=SimpleNamespace(status='READY',cut=cut,past_digest='past_'+str(cut),
              location=np.zeros(17),pi=np.full((17,7),.8),counts=np.full(17,100),
              key_counts=np.full((17,7),100),denominator=np.full(7,150))
        fit=directory/'fits'/(key+'.json')
        fitsha=put(fit,dict(prefix_key=key,prefix=dict(cut=cut,past_digest=prefixes[cut].past_digest)))
        rows.append(dict(tag=tag,block=block,prefix_key=key,fit=dict(path='fits/'+fit.name,sha256=fitsha)))
    receipt=directory/'FIT_RECEIPT.json'
    receiptsha=put(receipt,dict(completed=True,unique_prefixes=13,delivery_keys=54,scopes=rows))
    first=directory/'first'/'TRAIN_RESULT.json';cut=min(prefixes);prefix=prefixes[cut]
    firstsha=put(first,dict(result=dict(passed=True),cut=cut,past_digest=prefix.past_digest,
          location=prefix.location.tolist(),pi=prefix.pi.tolist()))
    put(first.parent/'RUN_INTENT.json',dict(files={str(policy.relative_to(caller.base.REPO)):sha256(policy.read_bytes()).hexdigest()}))
    parity=directory/'PARITY.json';paritysha=put(parity,dict(passed=not bad_parity,input_sha256=dict(first=firstsha)))
    args=Namespace(root_authorized=True,workers=3,per_cut_seconds=10.,out=str(directory/'out'),
          primary_receipt=str(receipt),primary_receipt_sha256=receiptsha,first_result=str(first),
          first_result_sha256=firstsha,first_parity=str(parity),first_parity_sha256=paritysha)
    calls=[];loads=[]
    class Process:
        def __init__(self,target,args):self.target=target;self.args=args;self.exitcode=None
        def start(self):
            prefix,_,out=self.args;out=Path(out);calls.append(prefix.cut)
            okay=not fail or len(calls)!=1
            caller.store(out/'TRAIN_RESULT.json',dict(result=dict(passed=okay),cut=prefix.cut))
            caller.store(out/'DONE.json',dict(passed=okay));self.exitcode=0
        def is_alive(self):return False
        def join(self,timeout=None):pass
    def read(_):loads.append(True);return object()
    def git(command,**kwargs):return (caller.base.REPO/command[2].split(':',1)[1]).read_bytes()
    with patch.object(caller.base,'preflight',return_value=(config,{})),patch.object(caller.subprocess,'check_output',side_effect=git),\
         patch.object(source,'load',side_effect=read),patch.object(train_source,'prepare',side_effect=lambda _,cut:prefixes[int(cut.astype('int64'))]),\
         patch.object(caller.mp,'get_context',return_value=SimpleNamespace(Process=Process)):
        if bad_parity:
            try:caller.run(args)
            except ValueError:pass
            else:raise AssertionError('bad first parity accepted')
            assert not loads and not calls
            return
        status=caller.run(args)
    assert len(loads)==1 and cut not in calls
    if fail:
        assert status==1 and len(calls)==3 and (Path(args.out)/'STOP.json').exists()
        assert not (Path(args.out)/'TRAIN_RECEIPT.json').exists()
    else:
        report=json.loads((Path(args.out)/'TRAIN_RECEIPT.json').read_text())
        assert status==0 and len(calls)==12 and len(set(calls))==12
        assert len(report['prefix_keys'])==13 and len(report['delivery_keys'])==54 and len(report['scopes'])==18
        assert report['new_model_prefixes']==12 and report['reused_first_cut']
        assert not report['passed'] and not report['quality_admission'] and report['forecast_receipt_sha256'] is None


def source_case():
    root=source.REPO;here=Path('/fake/qualified')
    contract=dict(qualified_reader_lock_path='fake_lock',qualified_reader_lock_sha256='1'*64,
          code_chain_sha256={'fake_resolver':'2'*64},source_metadata='fake_csv',source_metadata_sha256='3'*64,
          source_path='/fake/raw',source_file_sha256='4'*64)
    hashes={str(root/'fake_lock'):'1'*64,str(root/'fake_closure'):'5'*64,
            str(root/'fake_resolver'):'2'*64,str(root/'fake_csv'):'3'*64,'/fake/raw':'4'*64};seen=[]
    def opaque(path):seen.append(str(path));return hashes[str(path)]
    def text(path,*args,**kwargs):
        if path==here/'SOURCE_CONTRACT.json':return json.dumps(contract)
        if path==root/'fake_lock':return json.dumps(dict(files={'fake_closure':'5'*64}))
        raise AssertionError('unexpected source metadata read')
    modules={'models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.readers':SimpleNamespace(HERE=here,opaque=opaque),
             'models_v2.gl3v.gibrid.krug39_41_core':SimpleNamespace(PRICE=Path('/fake/raw'))}
    def parquet(path,columns,filters):
        assert set(hashes)<=set(seen) and columns==['date','ticker','rv']
        assert filters==[('date','>=',pd.Timestamp('2014-06-09')),('date','<',pd.Timestamp('2018-01-01'))]
        return pd.DataFrame(dict(date=pd.to_datetime(['2014-06-09','2017-12-31']),ticker=['AFLT','AFLT'],rv=[1.,2.]))
    with patch.object(Path,'read_text',text),patch.dict(sys.modules,modules),patch.object(pd,'read_parquet',parquet):
        assert len(source.load(True))==2 and seen.count('/fake/raw')==2
        for target in ('/fake/raw',str(root/'fake_csv'),str(root/'fake_closure')):
            modules['models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.readers'].opaque=lambda path: '0'*64 if str(path)==target else hashes[str(path)]
            with patch.object(pd,'read_parquet') as reader:
                try:source.load(True)
                except ValueError:pass
                else:raise AssertionError('source mutation accepted')
                reader.assert_not_called()


def worker_case(out):
    from . import train_solver,train_polish
    config=dict(tau=1.,options=dict(gtol=1e-7,maxiter=2000))
    prefix=SimpleNamespace(cut=16436,batches=((16230,np.array([0]),np.array([.1])),),
          location=np.zeros(1),pi=np.ones((1,7)),counts=np.array([100]),key_counts=np.ones((1,7)),
          denominator=np.ones(7),active=np.ones(1,bool),past_digest='invented')
    old=dict(passed=True,status='CONVERGED');order=[]
    def fit(batches,location,start,cut,tau,options,emit):
        assert start==16230 and cut==16436 and options['gtol']==1e-7
        order.append('old');return old
    def polish(point,location,batches,tau,options,emit):
        assert point is old and options['gtol']==1e-9 and options['maxiter']==2000
        order.append('polish');return dict(passed=True,status='CONVERGED')
    out.mkdir()
    with patch.object(train_solver,'fit',side_effect=fit),patch.object(train_polish,'polish',side_effect=polish):
        caller.worker(prefix,config,out)
    assert order==['old','polish'] and json.loads((out/'DONE.json').read_text())['passed']


def main():
    with patch.object(caller.base,'preflight') as preflight:
        try:caller.run(Namespace(root_authorized=False))
        except PermissionError:pass
        else:raise AssertionError('default source permission accepted')
        preflight.assert_not_called()
    with patch('pathlib.Path.read_bytes') as reader:
        try:source.load(False)
        except PermissionError:pass
        else:raise AssertionError('default source loader accepted')
        reader.assert_not_called()
    with tempfile.TemporaryDirectory() as temporary:
        root=Path(temporary)
        exercise(root/'success');exercise(root/'failure',fail=True);exercise(root/'parity',bad_parity=True)
        worker_case(root/'worker')
    source_case()
    print('PASS all13 invented orchestration: 13/18/54; one source; reuse first; 12 jobs; 3-worker first-failed batch; default deny')


if __name__=='__main__':main()

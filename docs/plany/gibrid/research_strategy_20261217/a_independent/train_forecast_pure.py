"""Invented forecast clocks/receipts only; no actual source/fit/forecast reads."""
from argparse import Namespace
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
from . import train_forecast as caller
from . import train_forecast_io as io
from . import train_forecast_source as source
from .train_forecast_core import civil,block,compare
from .train_predict import law,refilter,forecast
from .train_source import prepare,NAMES
from .train_allcuts import scopes


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
    return sha256(path.read_bytes()).hexdigest()


def packet(path,arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:np.savez(stream,**arrays)
    return sha256(path.read_bytes()).hexdigest()


def clock_case():
    theta=np.zeros(6);theta[1]=.4;c=np.array([-3.])
    past=((0,np.array([0]),np.array([-2.9])),(1,np.array([],int),np.array([])))
    updates=((2,np.array([0]),np.array([-3.1])),(3,np.array([0]),np.array([100.])))
    axis=np.array([2,3],dtype='datetime64[D]');pi=np.ones((1,7))
    result=civil(theta,c,pi,past,updates,axis)
    clean=civil(theta,c,pi,past,updates[:1],axis)
    np.testing.assert_array_equal(result['forecasts'],clean['forecasts'])
    # Query2 uses exactly past<=1; h1 targets3, never current2.
    model=law(theta,c);m,p,last=refilter(model,past)
    expected=forecast(model,m,p,last,2,pi,10000,1e-13,1e-13)
    np.testing.assert_array_equal(result['forecasts'][0],expected['forecast'])
    assert result['last_state_day'].tolist()==[1,2]
    assert not compare([1.],[1.+2e-11])['passed']
    assert not compare([1e-12],[1.1e-12])['passed']  # absolute alone cannot pass.


def end_to_end(root,corrupt=False,fixed_only=False,version='POLISH1'):
    frame=pd.DataFrame([(d,name,.01+.00001*i) for d in pd.date_range('2014-06-09','2018-01-02',freq='7D')
                        for i,name in enumerate(NAMES)],columns=['date','ticker','rv'])
    config_file=io.base.REPO/'__fake_POLISH2_config.json'
    config_body=json.dumps(dict(tau=1.,options=dict(json.loads((io.base.REPO/'docs/plany/gibrid/prospective_842/CONFIG842_CENTERED1.json').read_text())['options'],gtol=1e-10))).encode()
    config_sha=sha256(config_body).hexdigest()
    expected=scopes();fitrows=[];trainrows=[];fitmodels={};independent={};files={};civils={};native={}
    for (tag,label),cut in expected.items():
        identifier='new_'+str(cut);old='old_'+str(cut);prefix=prepare(frame,np.datetime64(cut,'D'))
        theta=np.zeros(222);point=dict(theta=theta.tolist(),J=-2.,passed=True)
        fitted=dict(passed=True,selected='DIAGONAL',diagonal=point,full=point,location=prefix.location.tolist())
        meta=dict(cut=cut,past_digest=prefix.past_digest,pi=prefix.pi.tolist(),counts=prefix.counts.tolist())
        fp=root/'primary'/'fits'/(identifier+'.json');fitsha=put(fp,dict(prefix_key=identifier,prefix=meta,result=fitted,config_sha256=config_sha))
        fitrows.append(dict(tag=tag,block=label,prefix_key=identifier,fit=dict(path='fits/'+fp.name,sha256=fitsha)))
        trained=json.loads(json.dumps(fitted));trained['diagonal']['theta'][0]=1e-14;trained['full']['theta'][0]=1e-14
        own=root/'own'/(old+'.json');ownsha=put(own,dict(cut=cut,past_digest=prefix.past_digest,
              location=prefix.location.tolist(),pi=prefix.pi.tolist(),result=trained))
        independent[old]=dict(path=str(own),sha256=ownsha);trainrows.append(dict(tag=tag,block=label,prefix_key=old))
        axis=np.arange(np.datetime64(cut,'D'),np.datetime64(cut+2,'D'));live=prepare(frame,axis[-1])
        updates=tuple(x for x in live.batches if x[0]>=cut)
        forecast=block(fitted,prefix.location,prefix.pi,prefix.batches,updates,axis)
        common=dict(names=np.array(NAMES),rules=np.array(['DYN842_D','DYN842_J']),prefix_key=np.array(identifier),Y=np.array([{'FORBIDDEN':'TARGET'}],dtype=object))
        error=forecast['absolute_tail_bound'];logs=np.full(error.shape,-np.inf)
        np.log(error,out=logs,where=error>0)
        arrays=dict(common,s=axis,cut=np.array(np.datetime64(cut,'D')),end=axis[-1],fitted=np.array(True),
              forecasts=forecast['forecasts'],state_mean=forecast['state_mean'].transpose(1,0,2),
              state_covariance=forecast['state_covariance'].transpose(1,0,2,3),tail_days=forecast['tail_days'],
              log_absolute_tail_bound=logs,log_relative_tail_bound=logs-np.log(forecast['forecasts']))
        name=tag+'_'+label+'.npz';p=root/'issued'/'civil'/name;civils[name]=packet(p,arrays)
        for hi,h in enumerate((1,5,22)):
            key=f'{tag}_{label}_{h}';axis_h=axis[:1] if h==5 else axis
            values=forecast['forecasts'][:,:len(axis_h),:,hi].copy()
            if corrupt and len(files)==0:values[0,0,0]*=1.00001
            p=root/'issued'/'native'/(key+'.npz')
            files[key]=dict(file='native/'+p.name,sha256=packet(p,dict(common,s=axis_h,h=np.array(h),forecasts=values)),fit_prefix_key=identifier)
            native[key]=SimpleNamespace(s=axis_h)
    fit=root/'primary'/'FIT_RECEIPT.json';fitsha=put(fit,dict(completed=True,unique_prefixes=13,delivery_keys=54,scopes=fitrows,config_sha256=config_sha))
    train=root/'own'/'TRAIN_RECEIPT.json';trainsha=put(train,dict(completed=True,independent_training_performed=True,
          prefixes=independent,delivery_keys=sorted(files),scopes=trainrows,protocol='NUMERICAL_POLISH2',optimization_gtol=1e-10))
    issued=root/'issued'/'FORECAST_RECEIPT.json';issuedsha=put(issued,dict(completed=True,files=files,civil_files=civils,
          fit_receipt_sha256=fitsha,current_Y_reads=0,quality=False,final_admission=False,numerical_version=version))
    args=Namespace(root_authorized=True,numerical_version=version,numerical_config=str(config_file),numerical_config_sha256=config_sha,fixed_theta_only=fixed_only,out=str(root/'out'),
          train_receipt='/missing/DO_NOT_READ_TRAIN' if fixed_only else str(train),train_sha256=None if fixed_only else trainsha,
          fit_receipt=str(fit),fit_sha256=fitsha,forecast_receipt=str(issued),forecast_sha256=issuedsha)
    original_read=Path.read_bytes
    def body(path):return config_body if path==config_file else original_read(path)
    def git(command,**kwargs):return (io.base.REPO/command[2].split(':',1)[1]).read_bytes()
    from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842 import readers
    def last(label):
        year=int(label[:4]);month=3*int(label[-1])-2 if 'Q' in label else 1
        return np.datetime64(f'{year}-{month:02d}-02','D')
    with patch.object(Path,'read_bytes',body),patch.object(io.base,'preflight',return_value=({},{})),patch.object(io.subprocess,'check_output',side_effect=git),\
         patch.object(source,'load',return_value=frame),patch.object(readers,'native_metadata',side_effect=lambda key,**kwargs:native[key]),\
         patch.object(caller,'end_day',side_effect=last):
        if corrupt:
            try:caller.run(args)
            except AssertionError:pass
            else:raise AssertionError('corrupt native civil projection accepted')
            assert (root/'out'/'STOP.json').exists();return
        assert caller.run(args)==0
        sample=json.loads((root/'out'/'full_2015Q1.json').read_text())
        if fixed_only:assert sample['independently_trained'] is None
        else:assert sample['independently_trained']['max_abs']>0
        last_packet=root/'issued'/files[sorted(files)[-1]]['file']
        last_packet.write_bytes(last_packet.read_bytes()+b'changed')
        with patch.object(io.np,'load') as decoder:
            try:io.snapshot(args)
            except ValueError:pass
            else:raise AssertionError('last packet SHA mutation accepted')
            decoder.assert_not_called()
        if version=='POLISH2':
            args.numerical_config_sha256='0'*64
            with patch.object(io.np,'load') as decoder:
                try:io.snapshot(args)
                except ValueError:pass
                else:raise AssertionError('wrong POLISH2 config hash accepted')
                decoder.assert_not_called()
    proof=json.loads((root/'out'/'FORECAST_VALIDATION.json').read_text())
    assert proof['passed'] and proof['independent_training_performed']==(not fixed_only) and len(proof['prefix_keys'])==13
    assert (root/'out'/'TRAIN_VALIDATION.json').exists()==(not fixed_only)
    assert proof['full_prediction_comparison_passed']==(not fixed_only)
    assert len(proof['delivery_keys'])==54 and proof['current_Y_reads']==0 and not proof['quality']


def main():
    with patch.object(io.base,'preflight') as preflight:
        try:io.snapshot(Namespace(root_authorized=False))
        except PermissionError:pass
        else:raise AssertionError('default actual snapshot permitted')
        preflight.assert_not_called()
    with patch.object(Path,'read_bytes') as reader:
        try:source.load(False)
        except PermissionError:pass
        else:raise AssertionError('default source permitted')
        reader.assert_not_called()
    clock_case()
    with tempfile.TemporaryDirectory() as temporary:
        root=Path(temporary);end_to_end(root/'valid');end_to_end(root/'bad_native',corrupt=True)
        end_to_end(root/'fixed_no_train',fixed_only=True)
        end_to_end(root/'polish2',version='POLISH2')
    print('PASS invented13/18/54 full TRAIN+forecast mapping; strict clock/native/tail; default before reads; no actual source/Y/fit')


if __name__=='__main__':main()

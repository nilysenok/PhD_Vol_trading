"""One invented54 delivery IO exercise; no actual sources/labels/metrics."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
from . import execute
from ..deep_841.losses import m17


def digest(path):return sha256(Path(path).read_bytes()).hexdigest()


def store(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open('x') as stream:json.dump(value,stream,allow_nan=False)


def packet(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:np.savez(stream,**value)
    return digest(path)


def exercise(root,corrupt=False):
    doc=root/'docs';quality=root/'quality';quality.mkdir(parents=True)
    config=root/'CONFIG.json';store(config,dict(fake=True))
    c=dict(quality_output='quality',forecast_root='issued',counter_after=999)
    files={};lineage={};exposure=[];ledger=[]
    definitions=[('full',str(y)+f'Q{q}') for y in (2015,) for q in (1,2,3,4)]+[('full','2016')]
    definitions +=[('T2019',str(y)+f'Q{q}') for y in (2015,2016,2017) for q in (1,2,3,4)]+[('T2019','2018')]
    for tag,label in definitions:
        year=int(label[:4]);month=3*int(label[-1])-2 if 'Q' in label else 1
        cut=np.datetime64(f'{year}-{month:02d}-01','D');s=cut+np.array([3,4]);end=cut+30
        y=np.ones((2,17));y[0,0]=0.;y[1,1]=np.nan;v=np.full(y.shape,cut+7)
        lj=np.full(y.shape,1.1);d=np.full(y.shape,1.05);j=np.full(y.shape,1.03)
        for h in (1,5,22):
            key=f'{tag}_{label}_{h}';common=dict(names=np.array([f'N{i}' for i in range(17)]),s=s,tag=np.array(tag),
                  block=np.array(label),h=np.array(h),cut=np.array(cut),end=np.array(end))
            body=doc/'native'/(key+'.npz');sha=packet(body,dict(common,Y=y,v=v,L_J=lj))
            lineage[key]=dict(civil_native=dict(path='native/'+body.name,sha256=sha))
            issued=root/'issued'/'native'/(key+'.npz');sha=packet(issued,dict(common,rules=np.array(['DYN842_D','DYN842_J']),forecasts=np.stack([d,j])))
            files[key]=dict(file='native/'+issued.name,sha256=sha)
            exposure.append(dict(key=key,labels_sha256=execute.value_hash(y),forecasts_sha256={
                  'L_J':execute.value_hash(lj),'DYN842_D':execute.value_hash(d),'DYN842_J':execute.value_hash(j)}))
            okay,weights=m17(y)
            for name,value in (('L_J',lj),('DYN842_D',d),('DYN842_J',j)):
                rho=y[okay]/value[okay];loss=float(np.sum(weights[okay]*(rho-np.log(rho)-1)))
                ledger.append(dict(branch=tag,block=label,h=h,rule=name,loss=loss))
    if corrupt:exposure[0]['labels_sha256']='0'*64
    path=quality/'EXPOSURE.jsonl';path.write_text('\n'.join(json.dumps(r) for r in exposure)+'\n')
    table=quality/'ledger.csv';pd.DataFrame(ledger).to_csv(table,index=False)
    bindings=dict(independent_train='fake_train',independent_forecast='fake_forecast')
    store(quality/'QUALITY_RECEIPT.json',dict(ledger_rows=1404,counter_after=999,independent_proofs=bindings,
          outputs_sha256={'ledger.csv':digest(table)},exposure_sha256=digest(path)))
    store(quality/'RUN_INTENT.json',dict(config_sha256=digest(config)))
    calls=[]
    def preflight(mode,root_read):calls.append((mode,root_read));return c,dict(files=files),{},bindings
    qa=SimpleNamespace(REPO=root,DOC=doc,CONFIG=config,frozen=lambda _:None,digest=digest,store=store,
          preflight=preflight,metadata=lambda c,name:dict(records=lineage))
    import models_v2.gl3v.gibrid.dynamic_joint_a as package
    with patch.object(package,'run842_evaluate',qa,create=True):
        if corrupt:
            try:execute.run(True,root/'out')
            except ValueError:pass
            else:raise AssertionError('changed exposure Y accepted')
            assert (root/'out'/'STOP.json').exists() and not (root/'out'/'DEEP_RECEIPT.json').exists()
        else:
            assert execute.run(True,root/'out')==0
            receipt=json.loads((root/'out'/'DEEP_RECEIPT.json').read_text())
            assert receipt['blocks']==54 and receipt['transport_rows']==162 and receipt['outer_task_rows']==306
            assert receipt['counter_before']==receipt['counter_after']==999 and receipt['new_candidates']==0
            tasks=pd.read_csv(root/'out'/'tasks_outer.csv')
            assert (tasks.groupby(['branch','contrast']).size()==51).all()
    assert calls==[('quality',True)]


def main():
    with patch.object(Path,'read_bytes',side_effect=AssertionError('read before root purpose')):
        try:execute.run(False)
        except PermissionError:pass
        else:raise AssertionError('default actual deep accepted')
    with tempfile.TemporaryDirectory() as temporary:
        root=Path(temporary);exercise(root/'good');exercise(root/'bad_identity',corrupt=True)
    print('PASS fake postquality842: 54blocks/162contrasts/306outertasks, exposure identity STOP, no counter change')


if __name__=='__main__':main()

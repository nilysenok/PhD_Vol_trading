"""Rebind qualified 842 DEVELOPMENT prefixes. All supervised pairs mature strictly before fitting."""
import json
from pathlib import Path
import numpy as np
from models_v2.gl3v.gibrid.dynamic_joint_a import run842_forecast_polish2 as archived
from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842 import readers,prefix
from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.keys import START,ENDS
from ..waves_884.experiment import ref,source,require,schedule,NAMES

HERE=Path(__file__).resolve().parent
VALID='1120fe8652104d57bc61341d08507585b27231fb95cf0fd58994caf3e227c03a'
START_DAY=int(START.astype(int))
OLD=HERE.parent/'early_842_forecasts_polish2'


def development():
    domain=source.preflight()[1:]
    cfg,_,ticket,fit_digest,fits=archived.preflight()
    path=HERE.parent/'early_842_independent_trained54_polish2/FORECAST_VALIDATION.json'
    require(ref.digest(path)==VALID,'842_PARENT_VALIDATION')
    proof=json.loads(path.read_text())
    require(proof['passed'] and proof['independent_training_performed'] and
            proof['full_prediction_comparison_passed'] and proof['fit_receipt_sha256']==fit_digest and
            proof['forecast_receipt_sha256']==ref.digest(OLD/'FORECAST_RECEIPT.json'),'842_PROOFS')
    files=json.loads((OLD/'FORECAST_RECEIPT.json').read_text())['files']
    require(set(files)==set(schedule()) and len(fits)==13 and cfg['source_endpoints']==ENDS,'SCOPE')
    for key,r in files.items():
        require(r['file']=='native/'+key+'.npz' and ref.digest(OLD/r['file'])==r['sha256'],'J_SHA')
    raw={}
    for tag,end in ENDS.items():
        frame=readers.source(end,root_read_allowed=True)
        a=np.zeros((frame.endpoint-START_DAY+1,17))
        keys=np.zeros_like(a,dtype=bool)
        for day in frame.days:
            if day>=START_DAY:
                for r in frame.marks(day,strict=True):
                    i=r.index
                    keys[day-START_DAY,i]=True
                    if r.status=='POSITIVE':
                        a[day-START_DAY,i]=r.value
        a.setflags(write=False)
        keys.setflags(write=False)
        raw[tag]=(a,keys,frame)
    for k in (0,1):
        narrow=raw['full'][k]
        np.testing.assert_array_equal(narrow,raw['T2019'][k][:len(narrow)])
    result={}
    for row in ticket['scopes']:
        t,b,key=row['tag'],row['block'],row['prefix_key']
        fit=fits[key]
        m=schedule()[f'{t}_{b}_1']
        a,keys,frame=raw[t]
        pre=prefix.build(frame,m['cut'],ticket['config_sha256'],ticket['code_digest'])
        require(pre.cache_key==key and pre.past_digest==fit['prefix']['past_digest']
                and pre.status=='READY' and fit['result']['passed'] and fit['result']['selected']=='FULL',
                'PREFIX')
        np.testing.assert_array_equal(pre.location,fit['prefix']['location'])
        np.testing.assert_array_equal(pre.pi,fit['prefix']['pi'])
        theta=np.array(fit['result']['selected_theta'],dtype=float)
        require(theta.shape==(222,) and np.isfinite(theta).all(),'THETA')
        result[t+'_'+b]=(pre,theta,a,keys)
    return domain,files,result


def train(rv,keys):
    require(rv.shape==keys.shape and np.all((rv<=0)|keys),'MASK')
    dates=np.flatnonzero(keys.any(1))
    target=np.zeros((len(dates),17,3))
    check=np.zeros_like(target)
    for i in range(17):
        ix=np.flatnonzero(keys[:,i])
        pos=np.searchsorted(dates,ix)
        for j,h in enumerate((1,5,22)):
            target[pos[:-h],i,j]=rv[ix[h:],i]
        # Independent event queue. Earlier queries mature only on a personal key.
        past=[]
        for k,r in enumerate(dates):
            if keys[r,i]:
                for j,h in enumerate((1,5,22)):
                    if len(past)>=h:
                        check[past[-h],i,j]=rv[r,i]
                past.append(k)
    np.testing.assert_array_equal(target,check)
    require(((target>0).sum(0)>0).all(),'COLD_TASK')
    return dates+START_DAY,target


def support():
    domain,files,groups=development()
    for title,(pre,theta,rv,keys) in groups.items():
        stop=pre.cut-START_DAY
        days,y=train(rv[:stop],keys[:stop])
        print(title,stop,len(days),int((y>0).sum(0).min()),int((y>0).sum()))
    print('READY',len(groups),len(files),len(domain[0]))


if __name__=='__main__':
    support()

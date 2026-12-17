"""Independent exact observer factory/export snapshot fixture; invented arrays only."""
from types import SimpleNamespace
from datetime import datetime
import numpy as np
import pandas as pd
from hashlib import sha256
from ..civil_provider_production_dev.capture import CaptureFactory,Exporter

def check():
    names=tuple('PURE_'+str(i) for i in range(17));H=(1,5,22);bank=SimpleNamespace(names=names,history16={h:[] for h in H},history19={h:[] for h in H},issues={})
    class Model:
        def __init__(self,branch,prefix,bank,cut):self.state=SimpleNamespace(parameters=np.ones((17,2)),state=np.zeros((5,17,1)))
    def merged(history,label,a):
        for k in ('s','v','i','z','rho'):a[label+'_'+k]=np.empty(0,dtype=int if k=='i' else float)
    def export(label,rows,ready,a):a[label+'_beta']=np.empty((0,10));a[label+'_rows']=np.empty(0)
    old=SimpleNamespace(H=H,merged=merged,level=SimpleNamespace(eligible=lambda *a:(None,{},None)),contrast=SimpleNamespace(eligible=lambda *a:(None,{},None)),export_fit=export)
    calls=[]
    def labels(panel,s,n,h):calls.append(tuple(panel.date));return np.full((len(s),17),np.nan),np.full((len(s),17),np.datetime64('NaT','D'))
    old.p=SimpleNamespace(labels=labels);old.trainer=SimpleNamespace(trainmask=lambda n,y,v:y>0)
    api=dict(np=np,pd=pd,old=old,Model=Model,sha256=sha256)
    factory=CaptureFactory(api,'full',2016,names);frame=pd.DataFrame([(n,d,1.,0.) for d in pd.to_datetime(['2015-01-02','2015-04-02']) for n in names],columns=['ticker','date','rv','jump']);emitted={}
    sink=Exporter(api,frame,'full',2016,names,factory,lambda key,a:emitted.setdefault(key,a))
    for block,cut,origin,value in [('2015Q1','2015-01-01','2015-01-02',1.),('2015Q2','2015-04-01','2015-04-02',2.)]:
        model=factory('full',frame[frame.date<pd.Timestamp(cut)],bank,np.datetime64(cut));assert type(model) is Model;model.state.state[:]=value
        for h in H:
            p={key:np.full((1,17),value) for key in ('B','XP','O','R','T0','L_J')};p.update(s=np.array([origin],dtype='datetime64[D]'),h=np.array(h),originblock=np.array(block),z16=np.zeros((1,17,16)),z19=np.zeros((1,17,19)),ready16=np.ones((1,17),bool),ready19=np.ones((1,17),bool))
            sink(p,'teacher')
    sink.finish();assert len(emitted)==6
    for key,a in emitted.items():
        expected=1. if '2015Q1' in key else 2.;assert (a['state_at_query']==expected).all() and (a['L_J']==expected).all()
    assert all(max(d)<=pd.Timestamp('2015-03-31') for d in calls[:3])
    try:factory('T2019',frame,bank,np.datetime64('2015-07-01'))
    except ValueError:pass
    else:raise AssertionError('branch factory leak')
    class Bad:
        def __new__(cls,*args):return SimpleNamespace()
    try:CaptureFactory({**api,'Model':Bad},'full',2016,names)('full',frame,bank,np.datetime64('2015-07-01'))
    except ValueError:pass
    else:raise AssertionError('alternative model type accepted')
    return dict(passed=True,observer_returns_exact_model=True,block_state_snapshots=True,source_labels_export_only=True,actual_source_oracle_reads=0)

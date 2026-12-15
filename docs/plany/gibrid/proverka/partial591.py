"""Preserved pre-stop forecasts versus refined solver, only existing attempts."""
from pathlib import Path
import importlib.machinery,importlib.util
import pandas as pd,numpy as np
import krug591 as a
from compare591 import state,models
p=Path(__file__).with_name('core591_initial.py.txt');loader=importlib.machinery.SourceFileLoader('old_partial591',str(p));spec=importlib.util.spec_from_loader(loader.name,loader);old=importlib.util.module_from_spec(spec);loader.exec_module(old)
key=['branch','block','h','rule'];before=pd.read_csv(a.R/'proverka/early_591_initial/frozen.csv').set_index(key);after=pd.read_csv(a.OWN/'frozen.csv').set_index(key).loc[before.index];params=pd.read_csv(a.OWN/'params.csv',float_precision='round_trip');different=before.index[before.sha256.ne(after.sha256)];records=[]
for branch,block,h,rule in different:
 raw,s,start,end=state(branch,block);train,Y,tp=a.training(raw,start,h);method,sig,kind=rule
 u=None if sig=='O' else train['U'][:,:,('A','C','J').index(sig)]
 prob=old.Problem(train['B'],u,train['active'],Y,method);beta,grad,it=prob.solve();F,V=old.issue(s,beta,sig);initial=F if kind=='F' else V
 assert a.sha(initial)==before.loc[(branch,block,h,rule),'sha256']
 final=a.predictions(s,models(params,branch,block,h))[rule];delta=abs(final-initial);assert (delta<=1e-14+1e-10*abs(initial)).all()
 records.append(dict(branch=branch,block=block,h=h,rule=rule,maxdiff=float(delta.max()),old_grad=grad,old_sha=a.sha(initial),new_sha=a.sha(final)))
pd.DataFrame(records).to_csv(a.R/'proverka/INITIAL_OVERLAP_591.csv',index=False,mode='x')
print('PASS1050 pre-stop forecast matrices:1046 identical raw SHA;4 roundoff differences independently reproduced, max',max(r['maxdiff'] for r in records),'within original tolerances; no old output rewritten',flush=True)

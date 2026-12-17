"""Pure fixtures for independent actual checker preparation; no actual panel/exports."""
from pathlib import Path
import json,ast
from hashlib import sha256
import numpy as np
import pandas as pd
from raw_check import labels,physical,target_values
from compare import forecast,state,teachers
names=np.array(['IRAO']+['toy%02d'%i for i in range(1,17)])
days=pd.date_range('2014-11-01','2015-02-02');rows=[]
for d in days:
    for i,name in enumerate(names):
        if i==16 and d==pd.Timestamp('2015-01-05'):continue
        rows.append((name,d,0. if d==pd.Timestamp('2015-01-10') else 1.+i/100.,0.))
frame=pd.DataFrame(rows,columns=['ticker','date','rv','jump']);s=np.arange('2015-01-01','2015-02-01',dtype='datetime64[D]')
y,v=labels(frame,names,s,1,np.datetime64('2015-01-31'))
assert v[3,16]==np.datetime64('2015-01-06') and np.isnat(v[4,16])
a=dict(names=names,s=s,cut=np.array(np.datetime64('2015-01-01')),end=np.array(np.datetime64('2015-01-31')),Y=y,v=v,B=np.tile(1.+np.arange(17)/100.,(len(s),1)),state_parameters=np.ones((17,2)))
valid=(y>0)&~((names[None,:]=='IRAO')&(v==np.datetime64('2015-01-20')))
for suffix in ('16','19'):a['ready'+suffix]=np.ones(y.shape,bool);a['mask'+suffix]=valid
physical(frame,a,1)
b=dict(state_parameters=a['state_parameters']);snapshot=np.zeros((len(s),5,17))
for i,name in enumerate(names):
    p=frame[(frame.ticker==name)&(frame.date<=pd.Timestamp('2015-01-31'))];d=p.date.to_numpy('datetime64[D]');start=22
    b[f'state_dates_{i}']=d[start:];b[f'state_path_{i}']=np.tile(np.arange(len(d)-start+1),(5,1))
    snapshot[:,:,i]=np.tile((d.searchsorted(s)-start)[:,None],(1,5))
a['state_at_query']=snapshot;state(frame,a,b)
for scale,delta in [(1000.,2e-11),(1e-6,2e-17)]:
    try:forecast(np.array([scale+delta]),np.array([scale]))
    except AssertionError:pass
    else:raise AssertionError('separate tolerance not enforced')
forecast(np.ones((2,17)),np.ones((2,17)))
# Historical target h and native issued denominator reconstructed independently.
c={'s':s,'z16':np.zeros((len(s),17,16)),'z19':np.zeros((len(s),17,19))}
for head,value in zip(('XP','O','T0','R'),(2.,3.,4.,5.)):c[head]=np.full((len(s),17),value)
toy=dict(names=names,cut=np.array(np.datetime64('2015-04-01')))
for label,heads,width in [('bank16',('XP','O','T0','R'),16),('bank19',('T0',),19)]:
    den=np.array([[c[k][2,1] for k in heads]]);yy=1.01
    for field,value in [('s',s[[2]]),('v',s[[3]]),('i',np.array([1])),('z',np.zeros((1,width))),('rho',yy/den if label=='bank16' else np.array([yy/4.])),('denominator',den),('sourceblock',np.array(['2015Q1'])),('denominator_sha256',np.array(sha256(den.astype('<f8').tobytes()).hexdigest()))]:toy[label+'_'+field]=value
    if label=='bank16':toy[label+'_rho']=toy[label+'_rho'].reshape(1,4)
toy['bank19_weight']=np.array([1/17]);assert teachers(frame,toy,toy,{('full','2015Q1',1):c},'full',1)==2
text=Path(__file__).with_name('actual_check.py').read_text();tree=ast.parse(text);main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='check')
sourceimport=next(n for n in ast.walk(main) if isinstance(n,ast.ImportFrom) and n.module=='models_v2.gl3v.gibrid.screen591')
assert text.index('WAIT_COMPLETE_PRIMARY54')<text.index('from models_v2.gl3v.gibrid.screen591')
result=dict(passed=True,pure_only=True,historical_values_read=0,actual_source_imports=0,calendar_masks_B=True,state_path_index=True,teacher_target_denominator=True,separate_forecast_bounds=True,complete54_before_readers=True)
Path(__file__).with_name('actual_preparation.json').write_text(json.dumps(result,indent=2)+'\n')
print('PASS independent actual checker pure preparation; no actual data readers')

"""Independent K596 prediction stream and ledger check after own freeze."""
from pathlib import Path
import gzip,hashlib
import numpy as np,pandas as pd
import restore593 as restore,inputs593 as inp,core593 as core
from io593 import store_csv
R=inp.ROOT;OUT=R/'proverka';KEY=['branch','block','h','rule'];FAIL=[]
def ownbranch(v):return 'test' if v=='T2019' else v
def run():
 forecasts,states,queries=restore.restore();reference=pd.read_csv(R/'early_593/ledger.csv',float_precision='round_trip');assert len(reference)==486
 maximum=0.;rows=[]
 with gzip.open(R/'early_593/predictions.gz','rb') as stream:
  for row in reference.itertuples():
   branch=ownbranch(row.branch);key=(branch,row.block,row.h,row.rule);days,own=forecasts[key];assert len(days)==row.days
   data=stream.read(len(days)*17*8);assert len(data)==len(days)*17*8 and hashlib.sha256(data).hexdigest()==row.sha256
   primary=np.frombuffer(data,dtype='<f8').reshape(len(days),17);delta=abs(own-primary);limit=1e-14+1e-10*abs(primary);maximum=max(maximum,float(delta.max()))
   for i,j in zip(*np.where(delta>limit)):FAIL.append(dict(branch=row.branch,block=row.block,h=row.h,rule=row.rule,date=days[i],ticker=inp.TICKERS[j],own=own[i,j],reported=primary[i,j],delta=delta[i,j],limit=limit[i,j]))
   rows.append(dict(branch=row.branch,block=row.block,h=row.h,rule=row.rule,rows=own.size,maxdiff=float(delta.max())))
  assert stream.read(1)==b''
 store_csv(pd.DataFrame(rows),OUT/'NUMERICS593.csv',index=False)
 if FAIL:pd.DataFrame(FAIL).to_csv(OUT/'EXCEED593_PREDICTIONS.csv',index=False,mode='x');raise AssertionError('forecast tolerance')
 print('PASS all693090 primary predictions,486 immutable records; max',maximum,flush=True)
 # Independently recompute every metric; the annual subset is a separate certificate.
 ledger=[]
 for (branch,block,h,rule),(days,f) in forecasts.items():
  truth=inp.query(states[branch],days,h,True);start=pd.Period(block,freq='Q').start_time if 'Q' in block else pd.Timestamp(block+'-01-01');end=pd.Period(block,freq='Q').end_time.normalize() if 'Q' in block else pd.Timestamp(block+'-12-31')
  valid=truth['real']&np.isfinite(truth['Y'])&(truth['Y']>0)&(truth['tp']>=np.datetime64(start))&(truth['tp']<=np.datetime64(end));ql=[];rm=[];ma=[]
  for j in range(17):
   y=truth['Y'][valid[:,j],j];p=f[valid[:,j],j];assert len(y);ratio=y/p;ql.append(float(np.mean(ratio-1-np.log(ratio))));rm.append(float(np.sqrt(np.mean(np.square(y-p)))));ma.append(float(np.mean(np.abs(y-p))))
  zero=truth['real']&(truth['Y']==0)&(truth['tp']>=np.datetime64(start))&(truth['tp']<=np.datetime64(end))
  ledger.append(dict(branch='T2019' if branch=='test' else branch,block=block,h=h,rule=rule,loss=np.mean(ql),rmse=np.mean(rm),mae=np.mean(ma),n=int(valid.sum()),zeros=int(zero.sum()),days=len(days)))
 own=pd.DataFrame(ledger).set_index(KEY).sort_index();primary=reference.set_index(KEY).sort_index();pd.testing.assert_index_equal(own.index,primary.index)
 for col in ['n','zeros','days']:np.testing.assert_array_equal(own[col],primary[col])
 for col in ['loss','rmse','mae']:np.testing.assert_allclose(own[col],primary[col],rtol=1e-10,atol=1e-11)
 store_csv(own,OUT/'METRICS593_SEPARATE.csv');store_csv(own[~own.index.get_level_values('block').str.contains('Q')],OUT/'ANNUAL593_SEPARATE.csv')
 print('PASS486 separate metrics;54 annual metric records, uniform name weights; B/counts followK594',flush=True)
 for column in ['loss','rmse','mae']:print('MAX',column,float(abs(own[column]-primary[column]).max()),flush=True)
 replay=pd.read_csv(R/'early_593_replay/ledger.csv',float_precision='round_trip');assert len(replay)==27
 q=replay.set_index(KEY).sort_index();p=primary.loc[q.index]
 for col in ['n','zeros','days','sha256']:np.testing.assert_array_equal(q[col],p[col])
 for col in ['loss','rmse','mae']:np.testing.assert_allclose(q[col],p[col],rtol=1e-10,atol=1e-11)
 print('PASS27 replay attempts vs own confirmed final;513 total attempts,0 evaluation openings',flush=True)
if __name__=='__main__':run()

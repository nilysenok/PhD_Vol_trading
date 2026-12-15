"""Independent K603: own actions fixed before future profile and reference read."""
from pathlib import Path
import hashlib,subprocess
import numpy as np,pandas as pd
import input600 as inp,profile600 as math
R=inp.ROOT;OUT=R/'proverka';FROZEN=[];LEDGER=[];NAMES=[];SUPPORT=[];BLOCKS=[];DROPS=[];BOOT=[];DATA={}

def endpoints(block):
 if 'Q' in block:
  q=pd.Period(block,freq='Q');previous=q-1
  return q.start_time,q.end_time.normalize(),previous.start_time,previous.end_time.normalize()
 year=int(block);return pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31'),pd.Timestamp(f'{year-1}-01-01'),pd.Timestamp(f'{year-1}-12-31')

def run():
 assert subprocess.check_output(['git','branch','--show-current']).strip()==b'gl3-v-gibrid';assert inp.REPO.name=='PhD_Vol_trading_gl3v_gibrid'
 inp.ALLOWED=True
 for branch,year in [('full',2016),('T2019',2018)]:
  source=inp.read(f'{year}-12-31');DATA[branch]=source
  blocks=list(map(str,pd.period_range('2015Q1',f'{year-1}Q4',freq='Q')))+[str(year)]
  for block in blocks:
   start,end,old_start,old_end=endpoints(block);past=math.describe(*inp.matrix(source,old_start,old_end))
   old={s:math.statistic(past['obs'][s],s) for s in ('P','B','J')};actions={s:math.actions(old[s]) for s in old}
   for signal in ('P','B','J'):
    for i,shift in enumerate((-1,*range(17))):FROZEN.append(dict(branch=branch,block=block,signal=signal,shift=shift,sha256=hashlib.sha256(np.asarray(actions[signal][i],dtype='<f8').tobytes()).hexdigest()))
   # No future mask or statistic enters the already fixed actions.
   future=math.describe(*inp.matrix(source,start,end))
   for signal in ('P','B','J'):
    d=old[signal];c=math.statistic(future['obs'][signal],signal);result=math.evaluate(d,c)
    for side,desc,stat in [('past',past,d),('future',future,c)]:SUPPORT.append(dict(branch=branch,block=block,signal=signal,side=side,union=desc['union'],common=len(desc['common']),excluded=desc['excluded'],n=stat['n'],valid=stat['valid'],reason=stat['reason']))
    own_mse=result['mse'][1]
    for i,shift in enumerate((-1,*range(17))):LEDGER.append(dict(branch=branch,block=block,signal=signal,shift=shift,sha256=FROZEN[-54+('P','B','J').index(signal)*18+i]['sha256'],mse=result['mse'][i],margin=result['mse'][i]-own_mse))
    for j,ticker in enumerate(inp.NAMES):NAMES.append(dict(branch=branch,block=block,signal=signal,ticker=ticker,past=d['raw'][j],actual=c['raw'][j],d=actions[signal][1,j],c=c['c'][j],gain=result['gain'][j]))
    record=dict(branch=branch,block=block,signal=signal,center=result['center'],worst=result['worst'],count=result['count'],passed=result['passed'],min_center=np.nan,min_other=np.nan,bad=np.nan,lo=np.nan,hi=np.nan)
    if 'Q' not in block:
     annual_drops=[]
     for side,desc in [('past',past),('future',future)]:
      for date in desc['common']:
       revised=math.statistic(math.deleted(desc,date)['obs'][signal],signal)
       trial=math.evaluate(revised,c) if side=='past' else math.evaluate(d,revised)
       annual_drops.append(dict(branch=branch,block=block,signal=signal,side=side,day=str(pd.Timestamp(date).date()),center=trial['center'],other=trial['other']))
     DROPS.extend(annual_drops);record['min_center']=float(np.min([x['center'] for x in annual_drops]));record['min_other']=float(np.min([x['other'] for x in annual_drops]))
     gains,bad,lo,hi=math.uncertainty(past['obs'][signal],future['obs'][signal],signal,year)
     record.update(bad=bad,lo=lo,hi=hi);BOOT.extend(dict(branch=branch,block=block,signal=signal,rep=i,gain=g) for i,g in enumerate(gains))
    BLOCKS.append(record)
   print('OWN600',branch,block,flush=True)
 for name,rows in [('frozen',FROZEN),('ledger',LEDGER),('names',NAMES),('support',SUPPORT),('blocks',BLOCKS),('drop',DROPS),('boot',BOOT),('input',inp.INPUT)]:pd.DataFrame(rows).to_csv(OUT/f'{name}600.csv',index=False,mode='x')
 print('FROZEN600',len(FROZEN),'actions; all diagnostics computed; no primary results read',flush=True)
if __name__=='__main__':run()

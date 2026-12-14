"""R7 forecast freeze before any evaluation-fact attachment."""
from pathlib import Path
from decimal import Decimal
from datetime import datetime,timezone
import json,hashlib
import numpy as np
import pandas as pd
from independent import predict,QCOL,RULES,r3
from admission import inputs
HERE=Path(__file__).resolve().parent

def order(p):return p.sort_values(['date','ticker','anchor']).reset_index(drop=True)
def build():
 permit=json.loads((HERE/'ADMISSION.json').read_text());assert permit['status']=='PASS_VAL2018_OFFLINE';names=permit['tickers'];raw,cal,manifest=inputs();allq,facts=r3.join_quotes(raw);history=allq.merge(facts[['ticker','date','tp','rv']],on=['ticker','date'],validate='one_to_one');query=allq.loc[allq.date.dt.quarter.ge(2),QCOL].reset_index(drop=True);p,cells,stats,checks,coverage=predict(query,history,names,True);assert len(p)==5848
 frozen=HERE/'FORECAST_FROZEN.csv.gz';p.to_csv(frozen,index=False,compression='gzip');(HERE/'FREEZE.json').write_text(json.dumps(dict(sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),utc=datetime.now(timezone.utc).isoformat(),rows=len(p),columns=p.columns.to_list(),target_fields_present=False,card_sha256=permit['card_sha256']),indent=2)+'\n');print('FROZEN',len(p),'target-free rows',flush=True)
 for quarter,tau in [(2,'2018-04-01'),(3,'2018-07-01'),(4,'2018-10-01')]:
  q=query.loc[query.date.dt.quarter.eq(quarter)].reset_index(drop=True);baseline=order(p.loc[p.quarter.eq(quarter)]);cut=history.loc[history.date.lt(tau)&history.tp.lt(tau)];pd.testing.assert_frame_equal(baseline,order(predict(q,cut,names)),check_exact=True);changed=history.copy();changed.loc[~(changed.date.lt(tau)&changed.tp.lt(tau)),'rv']=99999.;pd.testing.assert_frame_equal(baseline,order(predict(q,changed,names)),check_exact=True);first=q.date.eq(q.date.min());pd.testing.assert_frame_equal(order(baseline.loc[baseline.date.eq(q.date.min())]),order(predict(q.loc[first].reset_index(drop=True),cut,names)),check_exact=True);print('PREFIX PASS',quarter,len(cut),len(q),flush=True)
 cells.to_csv(HERE/'CELLS.csv',index=False);stats.to_csv(HERE/'PAIRS.csv',index=False);coverage.to_csv(HERE/'GROUPS.csv',index=False);(HERE/'SOLVER.json').write_text(json.dumps(checks,indent=2)+'\n');facts.to_csv(HERE/'FACTS.csv',index=False);p=p.merge(facts,on=['ticker','date'],validate='many_to_one');numeric=p.copy()
 for c in ['a','lower','upper']+[f'{s}_{r}' for s in ['raw','clip'] for r in RULES]:numeric[c]=[float(v) for v in p[c]]
 numeric.to_parquet(HERE/'INDEPENDENT.parquet',index=False)
 # R6 reference is read only after the forecast file and its hash are fixed.
 old=pd.read_csv(HERE.parent/'r6/INDEPENDENT.csv',usecols=['ticker','date','C','I','raw_C','raw_I'],dtype={'C':str,'I':str,'raw_C':str,'raw_I':str},parse_dates=['date']);m=p.loc[p.anchor.eq('K14')].merge(old,on=['ticker','date'],validate='one_to_one');maximum=0.
 for a,b in [('raw_V','raw_C_y'),('clip_V','C'),('raw_I_x','raw_I_y'),('clip_I','I')]:
  x=np.array([float(v) for v in m[a]]);y=np.array([float(Decimal(v)) for v in m[b]]);np.testing.assert_allclose(x,y,rtol=1e-10,atol=0);maximum=max(maximum,float(np.max(np.abs(x/y-1))))
 print('R6 REPEATS PASS K14 V/I raw/clip max_relative',maximum,flush=True);print('SOLVER',checks,flush=True)
 return p
if __name__=='__main__':build()

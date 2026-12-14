"""Independent admitted R2 val2018 audit; direct loops + Decimal60 decisions."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import independent as own
from admission import ROOT,DOC,HARJ,SOURCE,COLS,FILTERS
HERE=Path(__file__).resolve().parent;OUT=DOC/'g006/reserve/r2';DATA=ROOT/'data/regen/gl3v_gibrid/g006/r2';NAMES=('K11.Jl15','K14.L6250.J5-6-8-10-12.W62.U125')
def gate():
 a=json.loads((HERE/'ADMISSION.json').read_text());assert a['status']=='PASS_VAL2018_OFFLINE';assert hashlib.sha256((DOC/'g006/reserve/R2.md').read_bytes()).hexdigest()==a['card_sha256'];assert hashlib.sha256((HERE/'independent.py').read_bytes()).hexdigest()==a['independent_code_sha256'];return a

def inputs(h):
 frames=[];record=json.loads((HERE/'PROVENANCE_SHA.json').read_text())
 for name in NAMES:
  path=SOURCE/f'HARJ_{name}_T2019_h{h}.parquet';assert hashlib.sha256(path.read_bytes()).hexdigest()==record[str(path)]
  p=pd.read_parquet(path,columns=COLS,filters=FILTERS).sort_values(['ticker','date']).reset_index(drop=True);p=p.loc[p.rv.gt(0)].reset_index(drop=True);assert p.ticker.nunique()==17 and len(p)=={1:4301,5:4233,22:3944}[h];frames.append(p)
 a,b=frames;pd.testing.assert_frame_equal(a[['ticker','date','tp','rv','step','rol']],b[['ticker','date','tp','rv','step','rol']],check_exact=True)
 p=b[['ticker','date','tp','rv','f']].copy();p['g']=a.f.to_numpy();q=p.loc[p.date.ge('2018-04-01')].copy().reset_index(drop=True);return q,p

def compare_table(own_table,stored,keys):
 x=own_table.set_index(keys).sort_index();y=stored.set_index(keys).sort_index();pd.testing.assert_index_equal(x.index,y.index);assert set(x.columns)<=set(y.columns);largest=0.;cells=0
 for c in x:
  if c in ['n','positive_quarters']:np.testing.assert_array_equal(x[c],y[c])
  else:
   np.testing.assert_allclose(x[c].to_numpy(float),y[c].to_numpy(float),rtol=0,atol=1e-10,equal_nan=True,err_msg=c);v=abs(x[c].to_numpy(float)-y[c].to_numpy(float));largest=max(largest,float(np.nanmax(v)) if np.isfinite(v).any() else 0.)
  cells+=len(x)
 return cells,largest

def audit():
 gate();summaries=[];calibration=[];register=[];checks=[];precision=[]
 for h in (1,5,22):
  query,history=inputs(h);p=own.predict(query,history);p['weight']=own.weights(p);p['quarter_weight']=0.
  for _,ix in p.groupby('quarter').indices.items():p.loc[ix,'quarter_weight']=own.weights(p.iloc[ix])
  saved=pd.read_parquet(DATA/f'h{h}.parquet').sort_values(['ticker','date']).reset_index(drop=True);p=p.sort_values(['ticker','date']).reset_index(drop=True)
  pd.testing.assert_frame_equal(p[['ticker','date','tp','rv','f','g']],saved[['ticker','date','tp','rv','f','g']],check_exact=True);np.testing.assert_array_equal(p.quarter,saved.quarter)
  for c in ['ua','ub','uc','wa','wb','wc']:np.testing.assert_array_equal(p[c].to_numpy(),saved[c].to_numpy(),err_msg=c)
  for c in ['z','d','prob','za','zb','da','db','dc','weight','quarter_weight']:np.testing.assert_allclose(p[c],saved[c],rtol=0,atol=1e-10,err_msg=c)
  # Stable algebra independently checked against conventional QLIKE subtraction.
  direct=own.qlike(p.rv,p.f)-own.qlike(p.rv,p.g);np.testing.assert_allclose(p.d,direct,rtol=0,atol=1e-10)
  for suffix in 'abc':
   near=p['d'+suffix].abs()<=1e-10;precision.append(dict(h=h,rule='R2'+suffix.upper(),near_zero=int(near.sum()),exact_action_disagreements=int((p['u'+suffix]!=saved['u'+suffix]).sum())))
  s,c=own.aggregates(p,h);summaries.append(s);calibration.append(c)
  for rule,g in s.groupby('rule'):
   allrow=g.loc[g.period.eq('all')].iloc[0];positive=int(g.loc[~g.period.eq('all'),'gain'].gt(0).sum());register.append(dict(h=h,rule=rule,period='val2018',gain=allrow.gain,positive_quarters=positive,passed=bool(allrow.gain>0 and positive>=2)))
  checks.append(dict(h=h,rows=len(p),exact_actions=3*len(p),direct_loss_max=float(abs(p.d-direct).max()),max_parameter_delta=max(float(abs(p[c]-saved[c]).max()) for c in ['prob','za','zb','da','db','dc'])));print('PASS R2',h,len(p),'rows;exact actions and selected forecasts;Decimal60;all query dates retained',flush=True)
 summaries=pd.concat(summaries,ignore_index=True);calibration=pd.concat(calibration,ignore_index=True);register=pd.DataFrame(register)
 saved_summary=pd.read_csv(OUT/'summary.csv',dtype={'period':str});saved_cal=pd.read_csv(OUT/'calibration.csv',dtype={'period':str});saved_reg=pd.read_csv(OUT/'registry.csv',dtype={'period':str})
 cells,diff=compare_table(summaries,saved_summary,['h','period','rule']);n,d=compare_table(calibration,saved_cal,['h','period','bin']);cells+=n;diff=max(diff,d);n,d=compare_table(register,saved_reg,['h','period','rule']);cells+=n;diff=max(diff,d)
 summaries.to_csv(HERE/'SUMMARY_INDEPENDENT.csv',index=False);calibration.to_csv(HERE/'CALIBRATION_INDEPENDENT.csv',index=False);register.to_csv(HERE/'REGISTRY_INDEPENDENT.csv',index=False);pd.DataFrame(checks).to_csv(HERE/'ROW_CHECK.csv',index=False);pd.DataFrame(precision).to_csv(HERE/'PRECISION.csv',index=False)
 result=dict(status='PASS',horizons=3,summary_rows=len(summaries),calibration_rows=len(calibration),registry_rows=len(register),scalar_comparisons=cells,maximum_aggregate_difference=diff,exact_actions=sum(r['exact_actions'] for r in checks),full_test2019_openings=0);(HERE/'CHECK_VAL.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':audit()

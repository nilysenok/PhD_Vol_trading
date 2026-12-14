"""Independent registered DEEP503 with special JOINT502/503/all6."""
import krug503 as a
import numpy as np
import pandas as pd
import json

def audit():
 a.require_gate();d=a.deep;n=503;summaries=[];groups=[];numerical=[]
 for period in ('full','T2019'):
  for h in (1,5,22):
   p=d.baseline(period,h)
   for k in (5,22,63):
    name=f'H503_P{k}';f=d.forecast(n,k,period,h);v,axes,l0,e0,e,noise=d.contributions(p,f);meta=dict(rule=name,period=period,h=h)
    groups.extend(dict(**meta,**g) for g in d.grouped(v,axes));summary=dict(**meta,**dict(zip(d.VALUES,v.sum(axis=0))),rmse0=float(np.sqrt(np.mean(e0*e0))),rmse=float(np.sqrt(np.mean(e*e))),mae0=float(e0.mean()),mae=float(e.mean()))
    for axis in axes:
     own=[row for row in groups if all(row[k2]==value for k2,value in meta.items()) and row['axis']==axis];np.testing.assert_allclose([sum(r[c] for r in own) for c in d.VALUES],v.sum(axis=0),rtol=2e-12,atol=2e-13)
    if period=='full':
     for source,rule,pred,suffix in [(152,a.BASE,p[a.BASE].to_numpy(),'0'),(503,name,f,'')]:
      stat=d.dm_stats(p,pred,h);np.testing.assert_allclose(list(stat.values()),d.old_dm(source,rule,h),rtol=2e-11,atol=2e-14);summary.update({key+suffix:value for key,value in stat.items()})
    else:summary.update({key:np.nan for key in ('mean0','mean','lrv0','lrv','dm0','dm')})
    summaries.append(summary);numerical.append(dict(**meta,**noise))
 cells,maximum=d.compare(summaries,pd.read_csv(a.ROOT/'deep_503/SUMMARY.csv'),['rule','period','h']);cnt,diff=d.compare(groups,pd.read_csv(a.ROOT/'deep_503/GROUPS.csv',dtype={'key':str}),['rule','period','h','axis','key']);cells+=cnt;maximum=max(maximum,diff)
 register=pd.read_csv(a.ROOT/'deep_503/REGISTER.csv');assert len(register)==1 and register.iloc[0].to_dict()==dict(round=503,rows=len(summaries),groups=len(groups),joint=18,openings=0)
 pd.DataFrame(numerical).to_csv(a.ROOT/'proverka/DEEP503_NUMERICAL.csv',index=False);print(json.dumps(dict(round=503,status='PASS',summaries=len(summaries),groups=len(groups),scalar_comparisons=cells,maximum_difference=maximum,diagnostic_openings=0,new_forecasts=0)),flush=True)
 a.joint_audit()
if __name__=='__main__':a.APPROVED=True;audit()

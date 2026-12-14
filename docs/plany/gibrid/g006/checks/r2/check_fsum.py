"""Independent non-BLAS sums of the same admitted R2 statistics, no new rules."""
import math,json
import numpy as np
import pandas as pd
import audit_val as audit
import independent as own
HERE=audit.HERE

def total(w,v):
 w=np.asarray(w,float);v=np.asarray(v,float);assert w.shape==v.shape and np.isfinite(w).all() and np.isfinite(v).all();return math.fsum(float(a)*float(b) for a,b in zip(w,v))

def loss(y,f):
 r=np.asarray(y,float)/np.asarray(f,float);assert np.isfinite(r).all() and (r>0).all();return r-np.log(r)-1

def run():
 audit.gate();rows=[];cal=[];traces=[]
 for h in (1,5,22):
  q,hist=audit.inputs(h);p=own.predict(q,hist)
  for period,g in [('all',p)]+[(str(k),v) for k,v in p.groupby('quarter',sort=True)]:
   w=own.weights(g);lf=loss(g.rv,g.f);lg=loss(g.rv,g.g);d=g.d.to_numpy();direct=lf-lg;assert np.max(abs(direct-d))<=1e-10;reserve=total(w,np.maximum(d,0));oracle=total(w,np.minimum(lf,lg))
   for rule,suffix in [('R2A','a'),('R2B','b'),('R2C','c')]:
    u=g['u'+suffix].to_numpy().astype(bool);false=u&(d<0);miss=(~u)&(d>0);gain=total(w,u*d);row=dict(h=h,period=period,rule=rule,n=len(g),K14=total(w,lf),K11=total(w,lg),score=total(w,loss(g.rv,g['w'+suffix])),oracle=oracle,gain=gain,reserve=reserve,used=gain/reserve if reserve>0 else np.nan,switch=total(w,u),false_mass=total(w,false),false_cost=total(w,np.where(false,-d,0)),missed_mass=total(w,miss),missed_cost=total(w,np.where(miss,d,0)),dmse=total(w,(g['d'+suffix].to_numpy()-d)**2),zloss=np.nan,brier=np.nan)
    if suffix in 'ab':row['zloss']=total(w,loss(g.z,g['z'+suffix]))
    if suffix=='b':row['brier']=total(w,(g.prob.to_numpy()-(g.z.to_numpy()>1))**2)
    assert abs(row['K14']-row['score']-gain)<=1e-10;rows.append(row)
   prob=g.prob.to_numpy();z=g.z.to_numpy()
   for b in range(5):
    selected=(prob>=b/5)&((prob<(b+1)/5) if b<4 else (prob<=1));mass=total(w,selected);cal.append(dict(h=h,period=period,bin=b,n=int(selected.sum()),mass=mass,expected=total(w[selected],prob[selected])/mass if mass else np.nan,actual=total(w[selected],z[selected]>1)/mass if mass else np.nan))
   traces.append(dict(h=h,period=period,rows=len(g),finite=True,direct_loss_difference=float(np.max(abs(direct-d)))))
 s=pd.DataFrame(rows);c=pd.DataFrame(cal);cells,diff=audit.compare_table(s,pd.read_csv(audit.OUT/'summary.csv',dtype={'period':str}),['h','period','rule']);n,d=audit.compare_table(c,pd.read_csv(audit.OUT/'calibration.csv',dtype={'period':str}),['h','period','bin']);cells+=n;diff=max(diff,d)
 s.to_csv(HERE/'SUMMARY_FSUM.csv',index=False);c.to_csv(HERE/'CALIBRATION_FSUM.csv',index=False);pd.DataFrame(traces).to_csv(HERE/'FINITE_SUM_CHECK.csv',index=False);result=dict(status='PASS',scalar_comparisons=cells,maximum_aggregate_difference=diff,all_finite=True,BLAS=False,qlike='direct ratio-minus-log-minus-one',tolerance=1e-10,new_rules=0);(HERE/'CHECK_FSUM.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':run()

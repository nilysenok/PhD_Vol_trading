"""Independent R7 forecast, pair-weight and first-order optimality checks."""
from pathlib import Path
from decimal import Decimal,localcontext
import json
import numpy as np
import pandas as pd
from independent import RULES,PREC,gradients,r3,frac,dec
from admission import inputs
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5];OUT=ROOT/'docs/plany/gibrid/g006/reserve/r7/out';TOL=Decimal('1e-10')
def dtable(path,keys):
 return pd.read_csv(path,dtype=str,keep_default_na=False).set_index(keys)
def close(x,y):
 x,y=Decimal(str(x)),Decimal(str(y));assert abs(x-y)<=TOL*max(1,abs(x),abs(y));return abs(x-y)
def main():
 p=pd.read_parquet(HERE/'INDEPENDENT.parquet').sort_values(['date','ticker','anchor']).reset_index(drop=True);a=pd.read_parquet(OUT/'h22.parquet').sort_values(['date','ticker','anchor']).reset_index(drop=True);pd.testing.assert_frame_equal(p[['ticker','date','anchor','quarter','F','G','tp','rv']],a[['ticker','date','anchor','quarter','F','G','tp','rv']],check_exact=True);fields=['a','lower','upper']+[f'{s}_{r}' for s in ['raw','clip'] for r in RULES];maximum=0.
 for c in fields:np.testing.assert_allclose(a[c],p[c],rtol=1e-10,atol=1e-10,err_msg=c);maximum=max(maximum,float(np.max(np.abs(a[c]-p[c])/np.maximum(1,np.abs(p[c])))))
 print('FORECASTS PASS rows',len(p),'numeric_cells',len(p)*len(fields),'max_scaled',maximum,flush=True)
 names=json.loads((HERE/'ADMISSION.json').read_text())['tickers'];own=dtable(HERE/'CELLS.csv',['quarter','anchor','ticker','rule']);other=dtable(OUT/'cells.csv',['quarter','anchor','ticker','rule']);assert set(own.index)==set(other.index);maxcell=Decimal(0);maxg=Decimal(0);maxcenter=Decimal(0);raw,cal,manifest=inputs();q,facts=r3.join_quotes(raw);history=q.merge(facts[['ticker','date','tp','rv']],on=['ticker','date'],validate='one_to_one');edge=dtable(OUT/'edges.csv',['quarter','anchor','rule','i','j']);ownedges=[];maxedge=Decimal(0)
 with localcontext() as ctx:
  ctx.prec=PREC
  for key in own.index:
   for field in ['b','theta']:
    x,y=own.loc[key,field],other.loc[key,field]
    if not x:assert not y
    else:maxcell=max(maxcell,close(x,y))
  for quarter in [2,3,4]:
   tau=pd.Timestamp(2018,3*quarter-2,1);t=history.loc[history.date.lt(tau)&history.tp.lt(tau)];complete=[]
   for tp,g in t.groupby('tp'):
    if len(g)==17 and set(g.ticker)==set(names):complete.append(g.set_index('ticker'))
   for anchor in ['K14','K11']:
    forecast='F' if anchor=='K14' else 'G';z=[[dec(frac(g.loc[name,'rv'])/frac(g.loc[name,forecast])) for name in names] for g in complete];T=len(z);pairs={r:[] for r in ['A','B','C']}
    for i in range(17):
     for j in range(i+1,17):
      shares=[v[i]/(v[i]+v[j]) for v in z];weights={'A':[Decimal(1)]*T,'B':[(v[i]+v[j])/2 for v in z],'C':[sum((v[k] for k in range(17) if k not in [i,j]),Decimal(0))/15 for v in z]}
      for rule,w in weights.items():
       total=sum(w,Decimal(0));share=sum((x*y for x,y in zip(w,shares)),Decimal(0))/total if T else Decimal('.5');mass=Decimal(T)/16;vp=mass*share;ess=total*total/sum((v*v for v in w),Decimal(0)) if T else Decimal(0);cov=sum(((x-total/T)*(y-sum(shares,Decimal(0))/T) for x,y in zip(w,shares)),Decimal(0))/T if T and rule!='A' else Decimal(0);key=(str(quarter),anchor,rule,names[i],names[j]);row=dict(quarter=quarter,anchor=anchor,rule=rule,i=names[i],j=names[j],weight=mass,vp=vp,ess=ess,share=share,cov=cov);ownedges.append(row)
       for field in ['weight','vp','ess','share','cov']:maxedge=max(maxedge,close(row[field],edge.loc[key,field]))
       pairs[rule].append((i,j,mass,share))
    for rule in ['A','B','C']:
     theta=[Decimal(other.loc[(str(quarter),anchor,name,rule),'theta']) for name in names];g,_=gradients(theta,pairs[rule]);error=max(abs(v) for v in g);center=abs(sum(theta,Decimal(0)));assert error<=Decimal('1e-65') and center<=Decimal('1e-62');maxg=max(maxg,error);maxcenter=max(maxcenter,center)
     for source in [own,other]:
      V=Decimal(source.loc[(str(quarter),anchor,names[0],'V'),'b'])
      for r in ['N','A','B','C']:assert abs(sum((Decimal(source.loc[(str(quarter),anchor,name,r),'b']) for name in names),Decimal(0))/17-V)<=Decimal('1e-55')*max(1,abs(V))
  pd.DataFrame(ownedges).to_csv(HERE/'EDGES.csv',index=False)
 print('CELLS PASS',len(own),'rows; max_absolute',maxcell,'EDGES PASS',len(ownedges),'rows; max_absolute',maxedge,flush=True);print('AUTHOR OPTIMALITY PASS max_gradient',maxg,'max_center',maxcenter,'both normalizations passed',flush=True)
if __name__=='__main__':main()

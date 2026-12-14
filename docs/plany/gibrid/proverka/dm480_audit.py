"""Independent DM_480 registered compatibility diagnosis, not forecasts."""
from pathlib import Path
import importlib.util
import math
import json
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.stats import norm
ROOT=Path(__file__).resolve().parents[4];DOC=ROOT/'docs/plany/gibrid';CRITICAL=float(norm.ppf(.995));GOALS={1:.292,5:.469,22:.678}

def lag_nw(T,h):return max(h-1,int(4*(T/100)**(2/9)))
def covariance(a,b,lag):
 a=np.asarray(a,float);b=np.asarray(b,float);assert len(a)==len(b) and len(a)>lag
 x=a-a.mean();y=b-b.mean();total=float(np.dot(x,y))
 for j in range(1,lag+1):total+=(1-j/(lag+1))*(np.dot(x[j:],y[:-j])+np.dot(y[j:],x[:-j]))
 return total/len(a)

def dm(x,lag):
 x=np.asarray(x,float);v=covariance(x,x,lag);m=float(x.mean());z=m*np.sqrt(len(x)/v) if v>0 else np.nan
 return dict(mean=m,lrv=v,dm=z,p2=float(2*norm.sf(abs(z))) if v>0 else 1.)

def real_roots(coeff):
 a,b,c=map(float,coeff)
 if a==0:return [] if b==0 else [-c/b]
 discriminant=b*b-4*a*c
 if discriminant<0:return []
 if discriminant==0:return [-b/(2*a)]
 q=-.5*(b+math.copysign(math.sqrt(discriminant),b));return sorted([q/a,c/q])

def compatibility(a,b,G,lag,critical=CRITICAL):
 a=np.asarray(a,float);b=np.asarray(b,float);T=len(a);ma=float(a.mean());mb=float(b.mean());Q=float(b.sum());assert Q>0 and G>=0
 va=covariance(a,a,lag);vb=covariance(b,b,lag);cab=covariance(a,b,lag)
 polynomial=np.array([T*mb*mb-critical**2*vb,-2*T*ma*mb+2*critical**2*cab,T*ma*ma-critical**2*va]);roots=real_roots(polynomial)
 variance_roots=real_roots([vb,-2*cab,va]);mean_roots=[ma/mb] if mb!=0 else []
 cap=min(1.,G/Q);cuts=sorted(set([0.,cap]+[x for x in roots+variance_roots+mean_roots if 0<=x<=cap]));intervals=[]
 excluded=set(roots+variance_roots+mean_roots)
 def valid(lam):
  d=dm(a-lam*b,lag);return bool(0<=lam<=cap and d['mean']>0 and d['lrv']>0 and d['dm']>critical)
 def endpoint(lam):return lam not in excluded and valid(lam)
 for left,right in zip(cuts[:-1],cuts[1:]):
  mid=left+(right-left)/2
  # Check every segment, including rejected regions, and both endpoints.
  for point in (left,mid,right):
   direct=covariance(a-point*b,a-point*b,lag);quadratic=va-2*point*cab+point*point*vb
   np.testing.assert_allclose(direct,quadratic,rtol=1e-12,atol=1e-14)
   if point in roots and ma-point*mb>0 and direct>0:
    np.testing.assert_allclose(dm(a-point*b,lag)['dm'],critical,rtol=1e-12,atol=1e-14)
  pm=float(np.polyval(polynomial,mid));vm=va-2*mid*cab+mid*mid*vb
  assert valid(mid)==bool(ma-mid*mb>0 and vm>0 and pm>0)
  if valid(mid):intervals.append(dict(left=float(left),right=float(right),left_closed=endpoint(left),right_closed=endpoint(right)))
 if cap==0 and endpoint(0):intervals=[dict(left=0.,right=0.,left_closed=True,right_closed=True)]
 return dict(Q=Q,mean_a=ma,mean_b=mb,vaa=va,vbb=vb,vab=cab,polynomial=polynomial.tolist(),roots=roots,variance_roots=variance_roots,mean_roots=mean_roots,cap=cap,intervals=intervals,empty=not bool(intervals))

def waterfill(a,G,lag):
 a=np.asarray(a,float);assert np.isfinite(a).all() and (a>=0).all() and 0<=G<=a.sum();need=float(a.sum()-G);lo=0.;hi=float(a.max())
 for _ in range(80):
  c=(lo+hi)/2
  if np.minimum(a,c).sum()<need:lo=c
  else:hi=c
 c=(lo+hi)/2;difference=np.minimum(a,c);loss=a-difference;result=dm(difference,lag)
 return dict(c=c,constructed_sum=float(loss.sum()),constructed_mean=result['mean'],constructed_lrv=result['lrv'],constructed_dm=result['dm'],constructed_p2=result['p2'],constructed_pass=bool(result['mean']>0 and result['lrv']>0 and result['dm']>CRITICAL))

@lru_cache(None)
def provider():
 spec=importlib.util.spec_from_file_location('checked411',Path(__file__).with_name('krugi411_413.py'));source=importlib.util.module_from_spec(spec);spec.loader.exec_module(source);return source

@lru_cache(None)
def inputs(h):
 source=provider()
 p=source.stream('full',h);assert p.date.dt.year.between(2017,2025).all() and p.ticker.nunique()==17
 assert not p.duplicated(['ticker','date']).any();weight=1/(17*p.groupby('ticker').ticker.transform('size'));out=[]
 for col in ('f_harj','H152_P22'):
  z=p.rv/p[col];loss=z-np.log(z)-1.;assert np.isfinite(loss).all() and loss.ge(0).all()
  out.append((loss*weight).groupby(p.date).sum().sort_index())
 pd.testing.assert_index_equal(out[0].index,out[1].index);return tuple(s.to_numpy() for s in out)

def calculate():
 rows=[]
 for h,G in GOALS.items():
  a,b=inputs(h);lag=lag_nw(len(a),h);original=dm(a-b,lag);maximum=len(a)*original['mean']**2/CRITICAL**2
  intervals=compatibility(a,b,G,lag);constructed=waterfill(a,G,lag)
  rows.append(dict(h=h,T=len(a),lag=lag,G=G,A=float(a.sum()),Q=float(b.sum()),critical=CRITICAL,original_mean=original['mean'],original_lrv=original['lrv'],original_dm=original['dm'],original_p2=original['p2'],max_lrv=maximum,lrv_ratio=original['lrv']/maximum,**{k:v for k,v in intervals.items() if k!='Q'},**constructed))
 return rows

def check(rows):
 stored=pd.read_csv(DOC/'review_480/DM.csv').set_index('h');cells=0
 for row in rows:
  h=row['h'];other=stored.loc[h]
  mapping=dict(A='A',Q='Q',G='G',dm='original_dm',lrv='original_lrv',ratio='lrv_ratio',limit='cap',cap='c',cap_dm='constructed_dm',cap_p='constructed_p2')
  for col,key in mapping.items():np.testing.assert_allclose(row[key],other[col],rtol=1e-12,atol=1e-14,err_msg=f'{h}/{col}');cells+=1
  np.testing.assert_allclose(row['roots'],json.loads(other.roots),rtol=1e-12,atol=1e-14,err_msg=f'{h}/roots');cells+=len(row['roots'])
  expected=';'.join(('[' if i['left_closed'] else '(')+format(i['left'],'.12g')+','+format(i['right'],'.12g')+(']' if i['right_closed'] else ')') for i in row['intervals']) or 'empty'
  assert expected==other.intervals,(h,expected,other.intervals)
  np.testing.assert_allclose(row['constructed_sum'],row['G'],rtol=1e-12,atol=1e-14)
 print('PASS DM_480:',cells,'scalar/root comparisons; all3intervals and endpoint inclusion; direct checks all segments/boundaries;80step examples sumG; no new forecasts or slices',flush=True)

if __name__=='__main__':
 assert (DOC/'review_480/DM.csv').is_file(),'Wait for registered DM.csv after476'
 rows=calculate();check(rows);print(json.dumps(rows,ensure_ascii=False,indent=2),flush=True)
 (DOC/'proverka/dm480_INDEPENDENT.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')

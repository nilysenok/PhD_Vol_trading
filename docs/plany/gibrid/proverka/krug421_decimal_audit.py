"""Prepared independent high-precision 421 kernel; no real reads before new gate.
Exact integer rolling moments of binary64 Y, then Decimal60 and Cholesky.
"""
from decimal import Decimal,localcontext
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
SCALE=1<<1074
ADMITTED=False

def require_new_gate():assert ADMITTED,'Wait for separate precision card and parent readiness signal'
def scaled(value):
 numerator,denominator=float(value).as_integer_ratio();assert SCALE%denominator==0
 return numerator*(SCALE//denominator)

def inverse_cholesky(A):
 m=len(A);L=[[Decimal(0) for _ in range(m)] for _ in range(m)]
 for i in range(m):
  for j in range(i+1):
   value=A[i][j]-sum((L[i][k]*L[j][k] for k in range(j)),Decimal(0))
   if i==j:assert value>0;L[i][j]=value.sqrt()
   else:L[i][j]=value/L[j][j]
 P=[[Decimal(0) for _ in range(m)] for _ in range(m)]
 for col in range(m):
  y=[]
  for i in range(m):y.append((Decimal(int(i==col))-sum((L[i][j]*y[j] for j in range(i)),Decimal(0)))/L[i][i])
  x=[Decimal(0) for _ in range(m)]
  for i in range(m-1,-1,-1):x[i]=(y[i]-sum((L[j][i]*x[j] for j in range(i+1,m)),Decimal(0)))/L[i][i]
  for i in range(m):P[i][col]=x[i]
 return P

def moments(integer_rows):
 m=len(integer_rows[0]);s=[sum(row[i] for row in integer_rows) for i in range(m)]
 cross=[[sum(row[i]*row[j] for row in integer_rows) for j in range(m)] for i in range(m)]
 return s,cross

def kernel(s,cross,current,n=252):
 with localcontext() as ctx:
  ctx.prec=60;m=len(s);C=[[n*cross[i][j]-s[i]*s[j] for j in range(m)] for i in range(m)]
  assert all(C[i][i]>=0 for i in range(m));sd=[Decimal(C[i][i]).sqrt() for i in range(m)]
  R=[[Decimal(C[i][j])/(sd[i]*sd[j]) if sd[i]*sd[j] else Decimal(0) for j in range(m)] for i in range(m)]
  for i in range(m):R[i][i]=Decimal(int(C[i][i]>0))
  ridge=Decimal(17)/252;P=inverse_cholesky([[R[i][j]+(ridge if i==j else Decimal(0)) for j in range(m)] for i in range(m)])
  e=[Decimal.from_float(float(v)) for v in current];out=[]
  for i in range(m):
   w=[-P[i][j]/(P[i][i]*P[j][j]).sqrt() if i!=j else Decimal(0) for j in range(m)];row=[]
   for sign in (1,-1):
    g=[max(sign*v,Decimal(0)) for v in w];total=sum(g)
    row.append(float(sum(a*b for a,b in zip(g,e))/total) if total>Decimal('1e-12') else 0.)
   out.append([*row,float(current[i])])
  return np.array(out)

def daily_decimal(Y,E):
 assert Y.index.equals(E.index) and Y.columns.equals(E.columns)
 values=Y.to_numpy();assert np.isfinite(values).all();integer_rows=[[scaled(v) for v in row] for row in values]
 if len(values)<=252:return pd.DataFrame(columns=['ticker','date','x1','x2','x3'])
 s,cross=moments(integer_rows[:252]);rows=[];m=len(s)
 for position in range(252,len(Y)):
  x=kernel(s,cross,E.iloc[position].to_numpy());rows.append(pd.DataFrame({'ticker':Y.columns,'date':Y.index[position],'x1':x[:,0],'x2':x[:,1],'x3':x[:,2]}))
  before=integer_rows[position-252];after=integer_rows[position]
  for i in range(m):
   s[i]+=after[i]-before[i]
   for j in range(m):cross[i][j]+=after[i]*after[j]-before[i]*before[j]
 return pd.concat(rows,ignore_index=True)

def selftest():
 rng=np.random.default_rng(42);values=rng.normal(size=(255,3));dates=pd.date_range('2000-01-01',periods=255)
 Y=pd.DataFrame(values,index=dates,columns=['A','B','C']);E=Y.sub(Y.median(axis=1),axis=0)
 result=daily_decimal(Y,E)
 # Rolling exact integer sums must match independent full-window recomputation.
 for position in range(252,255):
  window=[[scaled(v) for v in row] for row in values[position-252:position]];s,c=moments(window)
  direct=kernel(s,c,E.iloc[position].to_numpy());actual=result.loc[result.date.eq(dates[position]),['x1','x2','x3']].to_numpy()
  np.testing.assert_array_equal(direct,actual)
 # Direct Decimal covariance plus Gauss-Jordan reference, different inverse method.
 path=Path(__file__).with_name('krug421_precision.py');spec=importlib.util.spec_from_file_location('reference421',path);reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
 s,c=moments([[scaled(v) for v in row] for row in values[:252]]);own=kernel(s,c,E.iloc[252].to_numpy())
 for i in range(3):np.testing.assert_allclose(own[i,1],reference.exact(values[:252],E.iloc[252].to_numpy(),i)[0],rtol=1e-12,atol=1e-14)
 changed=Y.copy();changed.iloc[254]*=1000;EE=changed.sub(changed.median(axis=1),axis=0)
 mutation=daily_decimal(changed,EE);np.testing.assert_array_equal(result.loc[result.date.lt(dates[254]),['x1','x2','x3']],mutation.loc[mutation.date.lt(dates[254]),['x1','x2','x3']])
 flat=pd.DataFrame(np.ones((253,3)),index=pd.date_range('2000-01-01',periods=253));signals=daily_decimal(flat,flat*0);assert not signals[['x1','x2','x3']].to_numpy().any()
 assert not ADMITTED
 try:require_new_gate()
 except AssertionError:pass
 else:raise AssertionError('New real-data gate must stay closed')
 print('PASS precision preparation: exact rolling/direct moments, Decimal60 Gauss-Jordan reference, Cholesky, constants, future prefix, closed gate')
def run_real():
 require_new_gate()
 from functools import lru_cache
 import subprocess,hashlib
 path=Path(__file__).with_name('krugi420_422.py');spec=importlib.util.spec_from_file_location('checked_old420',path);prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
 ROOT,DATA,BASE=prev.ROOT,prev.DATA,prev.BASE;prev.APPROVED.add(421);prev.require_gate(421)
 card=ROOT/'kartochki/K424R_krug421.md';relative=str(card.relative_to(ROOT.parents[2]))
 assert card.read_bytes()==subprocess.check_output(['git','show','33ce46699b12877fa4cf19cfe91d6d12355f20a4:'+relative],cwd=ROOT.parents[2])
 print('PASS corrected card 33ce46699; SHA',hashlib.sha256(card.read_bytes()).hexdigest(),flush=True)
 numerical=[]
 @lru_cache(None)
 def history(period):
  Y,E=prev.raw(period);print('BEGIN exact integer / Decimal60 Cholesky',period,len(Y),flush=True)
  result=daily_decimal(Y,E);print('PASS Decimal60 all registered dates',period,result.date.nunique(),flush=True);return result
 @lru_cache(None)
 def forecasts(period,h,n):
  assert n==421;require_new_gate();base=prev.stream(period,h)
  x,date=prev.old.features(base,history(period),h);fit=base.copy();fit['F']=base[BASE];out={}
  for rule in prev.RULES[n]:
   p=base.copy();B,beta=prev.slopes.regression(fit,x,int(rule[1:]))
   p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date
   name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
   saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
   pd.testing.assert_series_equal(p.source_date,saved.source_date,check_names=False,check_exact=True)
   for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
   numerical.append(dict(period=period,h=h,rule=rule,max_dx=float(abs(x-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dforecast=float(abs(p[name]-saved[name]).max()),rows=len(p)))
   out[rule]=p
  return out
 prev.metrics.audit(421,predict=forecasts,rules=prev.RULES[421],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
 prev.core.binding.RULES[421]=prev.RULES[421];prev.core.binding.retained_baseline(421);prev.metrics.old.rmse_comparison(421)
 for rule in prev.RULES[421]:prev.metrics.old.benchmark_tables(421,rule)
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h,421)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/'deep_421/CHANNELS.csv').set_index(['h','channel']).sort_index()
 np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
 pd.DataFrame(numerical).to_csv(ROOT/'proverka/DECIMAL421_NUMERICS.csv',index=False)
 pd.DataFrame(prev.MANIFEST).to_csv(ROOT/'proverka/DECIMAL421_INPUT_MANIFEST.csv',index=False)
 print('PASS corrected 421 CHANNELS; only registered forecasts, metrics and comparisons',flush=True)

if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-admitted',action='store_true');args=parser.parse_args()
 selftest()
 if args.run_admitted:
  ADMITTED=True;run_real()

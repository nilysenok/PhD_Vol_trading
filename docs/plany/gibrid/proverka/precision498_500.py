"""Supplemental exact binary64 replay/count of archived Armijo decisions.
Independent final solver is krugi498_500.py; this replay deliberately preserves
old operation order to localize numerical branching, not to choose forecasts.
"""
import ast
import warnings
import numpy as np
import pandas as pd
import krugi498_500 as audit
EXPECTED={}
for line in (audit.ROOT/'precision499/DECIMAL.txt').read_text().splitlines():
 n,p,h,total,count,items=line.split(' ',5);EXPECTED[(int(n),p,int(h))]=(int(total),int(count),ast.literal_eval(items))

def cost(w,z,l,b,a,step,k):
 residual=np.expm1(-l)+l;mask=abs(l)<1e-4;t=l[mask];residual[mask]=t*t*(.5+t*(-1/6+t*(1/24-t/120)))
 return w@(z*residual+(1-z)*l)+(k*step)@(b-a+.5*step)

def replay(n,period,h):
 p=audit.source.stream(period,h);x=pd.read_parquet(audit.DATA/f'krug_480/H480_P22_{period}_h{h}.parquet',columns=['x1','x2','x3']).to_numpy();u=(p.C*p.M*(p.w*p.f_harj+(1-p.w)*p.L)).to_numpy();cash=(p.C*p.D).to_numpy();y=p.rv.to_numpy();ids=pd.factorize(p.ticker)[0];results={k:np.zeros_like(x) for k in (5,22,63)};trials=0;disputes=[]
 def learn(xx,yy,uu,cc,w,a,k,steps,quarter):
  nonlocal trials
  b=a.copy()
  if len(yy)==0:return b
  for iteration in range(steps):
   t=xx@b;arg=np.clip(t,-audit.LN2,audit.LN2);move=uu*np.exp(arg);F=move+cc;share=move/F;z=yy/F;q=share*(abs(t)<audit.LN2)
   g=xx.T@(w*q*(1-z))+k*(b-a);H=xx.T@((w*z*q*q)[:,None]*xx)+k*np.eye(3);d=np.linalg.solve(H,-g)
   assert np.isfinite(np.r_[g,H.ravel(),d]).all()
   if np.max(abs(d))<=1e-8:break
   for j in range(17):
    step=d/(2**j);ln_old=np.log1p(share*np.expm1(np.clip(xx@(b+step),-audit.LN2,audit.LN2)-arg));old=cost(w,z,ln_old,b,a,step,k)
    t_e=np.einsum('ij,j->i',xx,b);inc=np.einsum('ij,j->i',xx,step);shift=np.clip(inc,-audit.LN2-t_e,audit.LN2-t_e)-np.clip(0.,-audit.LN2-t_e,audit.LN2-t_e)
    new=cost(w,z,np.log1p(share*np.expm1(shift)),b,a,step,k);bound=(.25*g)@step;trials+=1
    if (old<=bound)!=(new<=bound):
     exact=audit.loss_change_model(xx,uu,cc,yy,w,b,b+step,a,k);assert (new<=bound)==(exact<=audit.Decimal.from_float(float(bound)))
     disputes.append((str(quarter),len(xx),int(k),iteration,j,float(old),float(new),float(bound),float(exact)))
    if old<=bound:b=b+step;break
   else:break
  return b
 for quarter,ix in p.groupby(p.date.dt.to_period('Q')).indices.items():
  past=np.flatnonzero(p.tp.to_numpy()<quarter.start_time.to_datetime64())
  if len(past)==0:continue
  xx,yy,uu,cc=(v[past] for v in (x,y,u,cash));groups=ids[past];common=learn(xx,yy,uu,cc,audit.market_weights(groups),np.zeros(3),17,1 if n==498 else 6,quarter)
  for ticker in np.unique(ids[ix]):
   own=groups==ticker;target=ix[ids[ix]==ticker]
   for k in results:results[k][target]=learn(xx[own],yy[own],uu[own],cc[own],np.ones(own.sum()),common,k,6 if n==500 else 1,quarter)
 for k,beta in results.items():
  old=pd.read_parquet(audit.DATA/f'initial{n}/krug_{n}/H{n}_P{k}_{period}_h{h}.parquet',columns=['b1','b2','b3']).to_numpy();np.testing.assert_array_equal(beta,old)
 total,count,items=EXPECTED[(n,period,h)];assert trials==total and len(disputes)==count,(n,period,h,trials,total,len(disputes),count)
 assert [row[:5] for row in disputes]==[row[:5] for row in items]
 for actual,stored in zip(disputes,items):
  np.testing.assert_array_equal(actual[5:8],stored[5:8]);assert (actual[-1]<=actual[-2])==(stored[-1]<=stored[-2])
 out=pd.DataFrame(disputes,columns=['quarter','history_rows','k','iteration','j','old','stable','threshold','decimal60']);out.to_csv(audit.ROOT/f'proverka/PRECISION_{n}_{period}_h{h}.csv',index=False)
 print(n,period,h,'PASS exact archived betas; trials',trials,'disputes',len(disputes),'all stable decisions confirmed Decimal60',flush=True)
if __name__=='__main__':
 import sys
 for n in map(int,sys.argv[1:] or ['499','500']):
  for period in ('full','T2019','extended'):
   for h in (1,5,22):replay(n,period,h)

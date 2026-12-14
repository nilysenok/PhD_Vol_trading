"""Localize registered x/b/B discrepancies; no extra outcomes or loss tables."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked453',Path(__file__).with_name('krugi453_455.py'));a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def audit():
 a.APPROVED.add(453);p=a.source.stream('full',5);x,d=a.source.old.features(p,a.history('full',453),5);fit=p.copy();fit['F']=p[a.BASE];rows=[]
 for rule in a.RULES[453]:
  stored=pd.read_parquet(a.DATA/f'krug_453/H453_{rule}_full_h5.parquet');B,beta=a.source.slopes.regression(fit,x,int(rule[1:]))
  xx=stored[['x1','x2','x3']].to_numpy();b=stored[['b1','b2','b3']].to_numpy();canon_B,canon_beta=a.source.slopes.regression(fit,xx,int(rule[1:]))
  bad=np.flatnonzero(abs(B-stored.B.to_numpy())>(1e-14+1e-12*abs(stored.B.to_numpy())))
  for i in bad:
   row=dict(rule=rule,ticker=p.ticker.iloc[i],date=str(p.date.iloc[i]),i=int(i),own_B=B[i],stored_B=stored.B.iloc[i],canonical_B=canon_B[i],max_dx=float(abs(x[i]-xx[i]).max()),max_db=float(abs(beta[i]-b[i]).max()))
   for j in range(3):row.update({f'x{j+1}_own':x[i,j],f'x{j+1}_saved':xx[i,j],f'b{j+1}_own':beta[i,j],f'b{j+1}_saved':b[i,j]})
   rows.append(row)
  print(rule,'xmax',abs(x-xx).max(),'bmax',abs(beta-b).max(),'Bmax',abs(B-stored.B.to_numpy()).max(),'canonical_Bmax',abs(canon_B-stored.B.to_numpy()).max(),'canonical_bmax',abs(canon_beta-b).max(),'outside',len(bad),flush=True)
 pd.DataFrame(rows).to_csv(a.ROOT/'proverka/PRECISION453_FIRST_FAILURE.csv',index=False)
if __name__=='__main__':audit()

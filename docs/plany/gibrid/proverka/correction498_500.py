"""Registered correction comparison of all old/new499–500 panels; no selection."""
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[4];DOC=ROOT/'docs/plany/gibrid';DATA=ROOT/'data/regen/gl3v_gibrid'
def audit(n):
 rows=[]
 for period in ('full','T2019','extended'):
  for h in (1,5,22):
   for k in (5,22,63):
    name=f'H{n}_P{k}';old=pd.read_parquet(DATA/f'initial{n}/krug_{n}/{name}_{period}_h{h}.parquet');new=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet');assert list(old)==list(new)
    changed=['b1','b2','b3','B',name];pd.testing.assert_frame_equal(old.drop(columns=changed),new.drop(columns=changed),check_exact=True)
    row=dict(round=n,period=period,h=h,k=k,n=len(old))
    for col in changed:row['changed_'+col]=int(np.count_nonzero(old[col].to_numpy()!=new[col].to_numpy()));row['max_'+col]=float(abs(old[col]-new[col]).max())
    rows.append(row)
 pd.DataFrame(rows).to_csv(DOC/f'proverka/CORRECTION_{n}.csv',index=False)
 print(n,'PASS all27 old/new panels: only beta/B/forecast changed, all inputs,targets,dates,X and keys exact; no new scores',flush=True)
if __name__=='__main__':
 for n in (499,500):audit(n)

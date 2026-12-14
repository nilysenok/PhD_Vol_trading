"""Card-specified exact common k22 background check; no additional loss breakdown."""
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
DATA=ROOT/'data/regen/gl3v_gibrid'

def audit():
 checked=0;rows=[]
 for period in ('full','T2019','extended'):
  for h in (1,5,22):
   reference=None;keys=None
   for n in (390,391,392):
    for rule in ('P5','P22','P63'):
     p=pd.read_parquet(DATA/f'krug_{n}/H{n}_{rule}_{period}_h{h}.parquet',columns=['ticker','date','tp','normal0','prob0','sizeJ0']);assert p.date.max()<=pd.Timestamp('2026-02-03') and p.tp.max()<=pd.Timestamp('2026-02-03')
     current=p[['normal0','prob0','sizeJ0']].to_numpy()
     if reference is None:reference=current;keys=p[['ticker','date','tp']]
     else:np.testing.assert_array_equal(reference,current);pd.testing.assert_frame_equal(keys,p[['ticker','date','tp']],check_exact=True);checked+=current.size
   rows.append(dict(period=period,h=h,rows=len(p),rules=9,equal_background=True))
 out=ROOT/'docs/plany/gibrid/proverka';pd.DataFrame(rows).to_csv(out/'BACKGROUND390_392.csv',index=False);print('PASS9period-h cells and9rules each;',checked,'exact background scalar comparisons')
if __name__=='__main__':audit()

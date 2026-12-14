"""Join already independently checked prefixes and validate provenance manifest."""
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1];r=ROOT/'proverka'
for out,early in [('INPUTS','INPUTS'),('SOURCES','sources'),('COMPONENT_SOURCES','component_sources'),('GRID_SOURCES','grid_sources')]:
 a=pd.read_csv(r/f'early_553/{early}.csv');b=pd.read_csv(r/f'{out}_553.csv');q=pd.concat([a,b],ignore_index=True)
 assert len(q)==(5 if out=='INPUTS' else 85)
 q.to_csv(r/f'{out}_ALL_553.csv',index=False)
 if out=='SOURCES':
  x=q.set_index(['end','ticker']);ref=pd.read_csv(ROOT/'deep_530/sources.csv').set_index(['end','ticker']).loc[x.index]
  np.testing.assert_array_equal(x.sha256,ref.sha256);np.testing.assert_array_equal(x.rows,ref.rows)
 print(out,len(q),'PASS')
a=pd.read_csv(r/'GRID_SOURCES_ALL_553.csv').sort_values(['end','ticker']).reset_index(drop=True)
b=pd.read_csv(r/'COMPONENT_SOURCES_ALL_553.csv').sort_values(['end','ticker']).reset_index(drop=True)
pd.testing.assert_frame_equal(a,b)
n=pd.read_csv(r/'NUMERICS_553.csv');u=n.drop_duplicates(['period','h','k']);assert len(u)==27 and u.n.sum()==752043
for _,z in n.groupby(['period','h','k']):
 for col in n.columns:assert z[col].nunique()==1
print('PASS85 S02 SHA,85 A522 RV/O source SHA,85 newgrid sourceSHA exact;27unique panels/752043values;9 CHANNELS repeat logs identical')

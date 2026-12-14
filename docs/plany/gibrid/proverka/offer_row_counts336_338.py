"""Independent coverage weighting check requested for T2019 h22 only."""
from pathlib import Path
import pandas as pd
D=Path(__file__).resolve().parents[4]/'data/regen/gl3v_gibrid'


def audit():
 base=pd.read_parquet(D/'krug_152/H152_P22_T2019_h22.parquet',columns=['ticker','date','tp'])
 counts=base.groupby('ticker').size().sort_index()
 assert len(counts)==17 and counts.nunique()==1
 for n in (336,337,338):
  for k in (5,22,63):
   p=pd.read_parquet(D/f'krug_{n}/H{n}_P{k}_T2019_h22.parquet',columns=['ticker','date','tp'])
   pd.testing.assert_frame_equal(p,base,check_exact=True)
   pd.testing.assert_series_equal(p.groupby('ticker').size().sort_index(),counts)
 print('PASS all17 papers have',counts.iloc[0],'rows;9 forecasts identical keys to152; raw-mean and M17 coverage limits coincide here')
 print(counts.to_string())


if __name__=='__main__':audit()

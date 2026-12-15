"""Independent frozen K592 BAND at all45 cuts and85 exact bit hashes."""
from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[1]
read=lambda p:pd.read_csv(p,float_precision='round_trip')
key=['cut','h','k','ticker','side']
a=pd.concat([read(R/'proverka/early_589/band.csv'),read(R/'proverka/BAND_589.csv')]).drop_duplicates()
assert not a.duplicated(key).any();a=a.set_index(key).sort_index();b=read(R/'deep_589/BAND.csv').set_index(key).sort_index();pd.testing.assert_index_equal(a.index,b.index)
assert len(a)==45*3*3*17*2 and a.index.get_level_values('cut').nunique()==45
largest=0.
for c in a:
 x=a[c].to_numpy();y=b[c].to_numpy()
 if c in ['n','others','other_dates','dates']:np.testing.assert_array_equal(x,y)
 else:
  assert (abs(x-y)<=1e-14+1e-12*abs(y)).all(),c
  largest=max(largest,float(abs(x-y).max()))
for tag in ('I','G','D'):assert (a['a'+tag]>0).all() and (a['a'+tag]<=a['b'+tag]).all()
assert a.others.between(0,16).all()
a.reset_index().to_csv(R/'proverka/BAND_ALL_589.csv',index=False,mode='x')
print('PASS BAND589',len(a),'rows45cuts, all counts exact, max',largest,'no exceedance',flush=True)
a=pd.concat([read(R/'proverka/early_589/bits.csv'),read(R/'proverka/BITS_589.csv')]);b=pd.concat([read(R/'early_589/BITS.csv'),read(R/'deep_589/BITS.csv')])
a=a.drop_duplicates().set_index(['end','ticker']).sort_index();b=b.drop_duplicates().set_index(['end','ticker']).sort_index();pd.testing.assert_frame_equal(a,b,check_exact=True);assert len(a)==85
print('PASS85 exact source bit SHA and personal query counts',flush=True)

"""K591 85 prescribed stock-prefix SHA; no forecast reconstruction or new rows."""
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parents[1]
checks=0
for folder,own in [('early_588','early_588_repeat/bits.csv'),('deep_588','BITS_588.csv')]:
 path=R/'proverka'/own if folder=='deep_588' else R/'proverka'/own
 a=pd.read_csv(path);b=pd.read_csv(R/folder/'BITS.csv')
 pd.testing.assert_frame_equal(a.sort_values(['end','ticker']).reset_index(drop=True),b[a.columns].sort_values(['end','ticker']).reset_index(drop=True))
 checks+=len(a);print('PASS',folder,len(a),'exact bitSHA')
assert checks==85;print('PASS85 total prescribed prefix hashes')

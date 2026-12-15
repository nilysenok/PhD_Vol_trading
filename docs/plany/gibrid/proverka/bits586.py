"""K589 exact int8 bit hashes on personal source query axes."""
from pathlib import Path
import sys
import pandas as pd
R=Path(__file__).resolve().parents[1]
final='--final-approved' in sys.argv
frames=[pd.read_csv(R/'proverka/early_586/bits.csv')]
if final:frames.append(pd.read_csv(R/'proverka/BITS_586.csv'))
a=pd.concat(frames).drop_duplicates();assert not a.duplicated(['end','ticker']).any()
b=pd.read_csv(R/'early_586/BITS.csv')
if final:b=pd.concat([b,pd.read_csv(R/'deep_586/BITS.csv')],ignore_index=True)
assert not b.duplicated(['end','ticker']).any()
a=a.set_index(['end','ticker']).sort_index();b=b.set_index(['end','ticker']).sort_index()
pd.testing.assert_frame_equal(a,b,check_exact=True)
assert len(a)==(85 if final else 34)
print('PASS exact bits586',len(a),'stock-prefix hashes; n personal requests, int8 C order t5,x5,t22,x22,t63,x63, all missing −1',flush=True)

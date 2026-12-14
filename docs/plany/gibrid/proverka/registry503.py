"""Registered attempts/openings accounting501–503, no forecast reads."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def audit():
 p=pd.read_csv(ROOT/'POPYTKI.csv');o=pd.read_csv(ROOT/'OTKRYTIYA.csv');prior=int(p.loc[p.krug.eq(500),'nomer'].max());end=int(p.loc[p.krug.eq(503),'nomer'].max());new=p.loc[p.nomer.gt(prior)&p.nomer.le(end)];assert len(new)==90 and new.krug.value_counts().to_dict()=={502:36,503:36,501:18}
 assert end==21015 and len(p.loc[p.nomer.le(end)])==21015
 start=o.loc[o.nomer.le(o.loc[o.krug.eq(500),'nomer'].max())].sort_values('nomer').iloc[-1];last=o.loc[o.nomer.le(o.loc[o.krug.eq(503),'nomer'].max())].sort_values('nomer').iloc[-1]
 for c,delta,total in [('nakop_pary_full',9,1838),('nakop_pary_T2019',9,1777),('nakop_chisla_full',27,5534),('nakop_chisla_T2019',27,5352)]:assert int(last[c]-start[c])==delta and int(last[c])==total
 opened=o.loc[o.nomer.gt(start.nomer)&o.nomer.le(last.nomer)];assert len(opened)==54 and opened.krug.value_counts().to_dict()=={501:18,502:18,503:18}
 print('PASS50118+50236+50336=90 attempts,54 opening rows,+9/+9 pairs,+27/+27 values;cumulative21015,1838/1777,5534/5352')
if __name__=='__main__':audit()

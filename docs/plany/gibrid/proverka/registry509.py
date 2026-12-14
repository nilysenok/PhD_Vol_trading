"""Registered attempts/openings accounting507–509, no forecast reads."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def audit():
 p=pd.read_csv(ROOT/'POPYTKI.csv');o=pd.read_csv(ROOT/'OTKRYTIYA.csv');prior=int(p.loc[p.krug.eq(506),'nomer'].max());end=int(p.loc[p.krug.eq(509),'nomer'].max());new=p.loc[p.nomer.gt(prior)&p.nomer.le(end)];assert len(new)==108 and new.krug.value_counts().to_dict()=={507:36,508:36,509:36}
 assert end==21231 and len(p.loc[p.nomer.le(end)])==21231
 start=o.loc[o.nomer.le(o.loc[o.krug.eq(506),'nomer'].max())].sort_values('nomer').iloc[-1];last=o.loc[o.nomer.le(o.loc[o.krug.eq(509),'nomer'].max())].sort_values('nomer').iloc[-1]
 for c,delta,total in [('nakop_pary_full',9,1856),('nakop_pary_T2019',9,1795),('nakop_chisla_full',27,5588),('nakop_chisla_T2019',27,5406)]:assert int(last[c]-start[c])==delta and int(last[c])==total
 opened=o.loc[o.nomer.gt(start.nomer)&o.nomer.le(last.nomer)];assert len(opened)==54 and opened.krug.value_counts().to_dict()=={507:18,508:18,509:18}
 print('PASS50736+50836+50936=108 attempts,54 opening rows,+9/+9 pairs,+27/+27 values;cumulative21231,1856/1795,5588/5406')
if __name__=='__main__':audit()

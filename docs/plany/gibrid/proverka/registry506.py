"""Registered attempts/openings accounting504–506, no forecast reads."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def audit():
 p=pd.read_csv(ROOT/'POPYTKI.csv');o=pd.read_csv(ROOT/'OTKRYTIYA.csv');prior=int(p.loc[p.krug.eq(503),'nomer'].max());end=int(p.loc[p.krug.eq(506),'nomer'].max());new=p.loc[p.nomer.gt(prior)&p.nomer.le(end)];assert len(new)==108 and new.krug.value_counts().to_dict()=={504:36,505:36,506:36}
 assert end==21123 and len(p.loc[p.nomer.le(end)])==21123
 start=o.loc[o.nomer.le(o.loc[o.krug.eq(503),'nomer'].max())].sort_values('nomer').iloc[-1];last=o.loc[o.nomer.le(o.loc[o.krug.eq(506),'nomer'].max())].sort_values('nomer').iloc[-1]
 for c,delta,total in [('nakop_pary_full',9,1847),('nakop_pary_T2019',9,1786),('nakop_chisla_full',27,5561),('nakop_chisla_T2019',27,5379)]:assert int(last[c]-start[c])==delta and int(last[c])==total
 opened=o.loc[o.nomer.gt(start.nomer)&o.nomer.le(last.nomer)];assert len(opened)==54 and opened.krug.value_counts().to_dict()=={504:18,505:18,506:18}
 print('PASS50436+50536+50636=108 attempts,54 opening rows,+9/+9 pairs,+27/+27 values;cumulative21123,1847/1786,5561/5379')
if __name__=='__main__':audit()

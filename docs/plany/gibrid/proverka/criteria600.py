"""Independent K603 full prespecified conjunction, no tuning of profile scale."""
from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[1];P=R/'proverka'
def run():
 b=pd.read_csv(P/'blocks600.csv',float_precision='round_trip');b.block=b.block.astype(str);rows=[]
 for branch,year,needed,total in [('full','2016',3,4),('T2019','2018',9,12)]:
  for signal in ('P','B','J'):
   part=b[b.branch.eq(branch)&b.signal.eq(signal)];outer=part[part.block.eq(year)].iloc[0];wins=int(part[part.block.str.contains('Q')].passed.sum());passed=bool(outer.passed and wins>=needed and outer['count']>=9 and outer.min_center>1e-10 and outer.min_other>1e-10 and outer.bad==0 and outer.lo>1e-10)
   rows.append(dict(branch=branch,signal=signal,wins=wins,total=total,outer=bool(outer.passed),passed=passed))
 own=pd.DataFrame(rows).set_index(['branch','signal']).sort_index();main=pd.read_csv(R/'early_600/decision.csv').set_index(own.index.names).sort_index();pd.testing.assert_frame_equal(own,main);own.to_csv(P/'DECISION600.csv');assert not own.passed.any();print('PASS6 independent prespecified decisions,0passed; both branches needed for any subsequent use')
if __name__=='__main__':run()

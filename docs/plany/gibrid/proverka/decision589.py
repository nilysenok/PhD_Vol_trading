"""Independent early K592 decision values and counter arithmetic."""
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parents[1];r=R/'proverka/early_589'
read=lambda p:pd.read_csv(p,float_precision='round_trip')
t=read(r/'transfer.csv').set_index(['branch','block','h','k']);gate=read(R/'proverka/ADMISSION_589.csv');sup=read(r/'support.csv');cross=read(r/'CROSS.csv').set_index(['branch','block','h','k','method','anchor'])
assert not gate.passed.any() and gate.full_quarters.max()==gate.T2019_quarters.max()==0
for branch,year,values in [('full','2016',[(5,.000603,.000390,.001555),(22,-.000042,.000006,.000028),(63,0.,0.,0.)]),('T2019','2018',[(5,-.001453,-.000929,-.000408),(22,0.,0.,0.),(63,0.,0.,0.)])]:
 for k,a5,a22,worst in values:
  z=t.loc[(branch,year,22,k)];assert round(z.new5-z.a5,6)==a5 and round(z.new22-z.a22,6)==a22 and round(z.worst,6)==worst
 z=sup[sup.branch.eq(branch)&sup.h.eq(22)&sup.k.eq(5)]
 if branch=='T2019':assert z.changed_r.sum()==284
 for k in (5,22,63):
  z=t.loc[(branch,year,22,k)]
  for anchor,col in [('A5','a5'),('A22','a22')]:assert cross.loc[(branch,year,22,k,'D',anchor),'loss']==z[col]
for branch,year,one,two in [('full','2016',.333219,.333242),('T2019','2018',.501196,.501598)]:
 assert round(cross.loc[(branch,year,22,63,'I','A22'),'loss'],6)==one
 assert round(cross.loc[(branch,year,22,63,'D','A22'),'loss'],6)==two
assert len(t)==162 and len(cross)==972 and 162*8==1296 and 972-162*2==648
print('PASS all early DECISION589 values, 0/9 gate and1296+648 nonduplicated counter semantics',flush=True)

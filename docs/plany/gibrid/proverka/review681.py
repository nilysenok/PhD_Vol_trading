from run681 import *
q=load('errors');w=q[~q.block.str.contains('Q')].copy()
w['Pdiff']=w.P-w.tau;w['Udiff']=w.U-w.tau
print(w.to_string(float_format='%.9f'))
g=load('groups')
for row in w.itertuples():
 a=g[(g.block==row.block)&(g.h==row.h)&(g.signal==row.signal)]
 d=a[a.axis=='date'];t=a[a.axis=='ticker'];mo=a[a.axis=='month']
 assert len(d)==row.days and len(t)==17 and len(mo)==row.month_total and (t.gain>1e-10).sum()==row.winners and (mo.gain>0).sum()==row.months
 assert abs(d.gain.max()/len(d)-row.peak)<1e-13
 print(row.block,row.h,row.signal,d.loc[d.gain.idxmax(),'key'],d.loc[d.gain.idxmin(),'key'],row.gain-row.peak,row.gain*1.e6,row.level*1.e6)
print(load('support')[['n','low','high','span','deltaF','deltaP']].agg(['min','max']))
print('total',q.n.sum(),q.missing.sum())
print('PASS')

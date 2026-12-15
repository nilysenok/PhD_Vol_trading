from review723 import *
x=t[t.block.isin(['2016','2018'])]
old=load(D/'groups722.csv')
for hdr,part in x.groupby(k):
 br,yr,h,r=hdr
 def axis_group(axis):return part[part.axis==axis].set_index('key')
 b=old[(old.block==yr)&(old.h==h)&(old.n>0)]
 for axis in ['month','ticker','t']:
  g=b[b.axis==axis].pivot(index='key',columns='rule',values='dq')
  ours=axis_group(axis).q
  check((g.XP-g[r]).loc[ours.index].values,ours.values)
 if r!='BT':continue
 print(yr,h)
 full=axis_group('all').loc['all']
 print('loss',full.q,full.k,full.j,full.mae,full.rmse)
 print('low',axis_group('low')[cols].to_string(float_format='%.11g'))
 print('state',axis_group('t')[cols].to_string(float_format='%.11g'))
 dates=axis_group('date');day=dates.q.idxmin()
 print('without',day,full.q-dates.q.min())
 profile=p[(p.block==yr)&(p.h==h)&(p.rule==r)]
 print('profile',profile[['level','shape']].mean().to_dict(),(profile[['level','shape']]>0).sum().to_dict())
print('orders',.1*(1.05-1.1*np.log1p(.1)/.1)/1.1,.1-np.log1p(.1),1/.9-1+np.log(.9))
print('PASS')

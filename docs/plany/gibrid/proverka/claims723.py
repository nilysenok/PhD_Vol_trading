from review723 import *
doc=(P/'deep_723/ANALIZ.md').read_bytes()
print(hashlib.sha256(doc).hexdigest())
for loss,n,m in [('mae',(6,35),(3,29)),('rmse',(5,17),(2,11))]:
 conflict=sign(a.q)*sign(a[loss])==-1
 for j,group in enumerate([out,~out]):
  i=group&conflict
  assert i.sum()==n[j] and (sign(b.q[i])*sign(b[loss][i])==-1).all()
  assert (sign(a.k[i])==sign(a.q[i])).all()
  assert (sign(q['shape'][i])==sign(a.q[i])).sum()==m[j]
assert (z.loc[out].n.sum(),a.loc[out].n.sum(),z.loc[~out].n.sum(),a.loc[~out].n.sum())==(7,74562,7,130584)
assert z.loc['T2019','2018',22,'BT'].n==1 and round(z.loc['T2019','2018',22,'BT'].q,9)==-.000000026
change=[]
for key,row in a[out].iterrows():
 br,yr,h,r=key
 sub=t[(t.branch==br)&(t.block==yr)&(t.h==h)&(t.rule==r)]
 def axis0(k):return sub[sub.axis==k].set_index('key')
 days=axis0('date')
 for dt in days[sign(row.q-days.q)*np.sign(row.q)==-1].index:change.append((yr,h,r,dt))
 if h!=22 or r!='BT':continue
 low=axis0('low').loc[['1','0']];level=q.loc[key].level;res=q.loc[key]['shape']
 print(yr,low.q.to_list(),row.q,row.k,level,res)
 first=yr=='2016'
 expected=[-.001372,.006726,.005354,.005400,.006484,-.001130] if first else [-.010490,.004984,-.005506,-.005446,-.005867,.000361]
 np.testing.assert_equal(np.round([*low.q,row.q,row.k,level,res],6),expected)
 assert (low.mae>0).all() and low.rmse['1']<0
 assert axis0('ticker').q.idxmin()=='MTLR'
 t1=q.loc[br,yr]
 for j in [1,5]:
  assert np.sign(t1.loc[j,'BT'].level)==np.sign(level) and np.sign(t1.loc[j,'BT']['shape'])==np.sign(res)
 assert t1.loc[22,'AT']['shape']*(1 if first else -1)>0
 assert t1.loc[22,'CT'].level>0 and t1.loc[22,'CT']['shape']*(-1 if first else 1)>0
 if first:continue
 np.testing.assert_equal(np.round(low.rmse.to_numpy(),9),[-.000001185,.000001788])
 for tag,n,pn in [('date',232,155),('month',11,5),('ticker',17,7)]:
  w=axis0(tag).q
  print(tag,len(w),(w>0).sum(),(w>1.e-12).sum())
  assert len(w)==n and (w>1.e-12).sum()==pn
 assert (axis0('t').q<0).all()
 dd=days.q['2018-04-09'];print(dd,row.q-dd)
 assert round(dd,6)==-.005028 and round(row.q-dd,6)==-.000478
assert sorted(change)==[('2018',h,'BT','2018-04-09') for h in [1,5]]
dates=a.index.get_level_values('block')
target=a[dates.isin(['2015Q3','2016Q2'])].xs((22,'BT'),level=['h','rule'])
print(target)
assert (target.q<0).all() and (target.mae>0).all() and (target.rmse>0).all()
assert round((.05-np.log1p(.05))/10,5)==.00012
print('ALL PASS')

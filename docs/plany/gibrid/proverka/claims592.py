from audit592 import *
z=load(D/'ledger592.csv');g=load(D/'groups592.csv');p=load(D/'params592.csv')
text=(P/'deep_592/ANALIZ.md').read_text()
for year,n,w,active,gr,s in [('2016',8,4/7,16,['0.00595','0.287','0.243'],[16,13,12]),('2018',19,.76,17,['0.00307','0.251','0.243'],[15,15,17])]:
 l=z[z.block==year].set_index(['rule','h'])
 a=p[p.block==year]
 assert len(a)==17 and (a.m44==n).all() and (a.rate==w).all()
 assert ((a.qI>0)&(a.vI>0)).sum()==active and ((a.qP>0)&(a.vP>0)).all()
 print(year,'G',a[['qG','vG','eG']].iloc[0].to_list())
 for col,target in zip(['qG','vG','eG'],gr):
  assert (abs(a[col]-float(target))<.5*10**(2-len(target))).all()
 for r in ['B','S','LP','ZP','XG','XI','XP']:
  claim=' '.join([r]+[("%.6f"%l.loc[(r,h),'loss']).replace('.',',') for h in H])
  assert claim in ' '.join(text.split())
 for r in ['B','XP']:
  claim=' '.join([year,r]+[("%.6f"%(l.loc[(r,22),m]*1e4)).replace('.',',') for m in ['rmse','mae']])
  assert claim in ' '.join(text.split())
 for h,k,m in zip(H,s,[11,9,7 if year=='2016' else 9]):
  xp=l.loc['XP',h];b=l.loc['B',h]
  assert xp.loss<min(l.loc[(r,h),'loss'] for r in ('B','LP','ZP'))
  assert (xp.loss>l.loc[('XI',h),'loss'])==(year=='2018')
  assert xp.rmse<b.rmse and (xp.mae>b.mae)==(year=='2016')
  d=g[(g.block==year)&(g.h==h)&(g.rule=='XP')&(g.n>0)].set_index(['axis','key'])
  assert (d.loc['t'].dq<0).all() and (d.loc['ticker'].dq<0).sum()==k
  u=d.loc['month'].dq
  print(year,h,'month wins',sum(u<0),'April',u[year+'-04'],'best',u.min(),'rest',u.sum()-u.min())
  assert (u<0).sum()==m
  if year=='2018':
   assert abs(u[year+'-04']+{1:.049917,5:.067099,22:.016929}[h])<5e-7
  if h==22:
   assert u.sum()-u.min()<0
   assert abs(d.loc[('ticker','MTLR'),'dq']+(.005987 if year=='2016' else .012932))<5e-7
   if year=='2016':
    assert abs(d.loc[('ticker','VTBR'),'dq']-.001282)<5e-7
    assert abs(u['2016-10']+.007123)<5e-7 and abs(u['2016-09']-.00466)<5e-7
print('ANALIZ PASS')

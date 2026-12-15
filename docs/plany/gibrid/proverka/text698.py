from claims698 import *
for year,t in ext('groups').query('h==22').groupby('block'):
 mat=t.pivot(index=['axis','key'],columns='rule',values='dq')
 delta=(mat.XP-mat.SR)*1e6
 nd=delta.loc['ticker'];mm=delta.loc['month']
 assert (delta.loc['t'][['0','1']]>0).all()
 print(year,len(mm),sum(mm!=0),sum(mm>0),nd.idxmax(),nd.idxmin())
 if year=='2016':assert sum(mm>0)==11 and (nd.idxmax(),nd.idxmin())==('IRAO','PHOR')
 else:
  assert sum(mm>0)==9 and (nd.idxmax(),nd.idxmin())==('ALRS','LSRG')
  assert round(mm['2018-03'])==158 and round(mm['2018-07'])==-34
for k,t in co[co.block.isin(['2016','2018'])&co.h.eq(22)&co.rule.isin(['SR','VR','AR'])].groupby(['block','ticker']):
 assert t.bx.nunique()==1 and t.b0.min()>0
print('PASS')

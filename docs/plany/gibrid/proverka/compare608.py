from base608 import *
def extra():
 cols=['branch','block','h','ticker']
 key=cols[:3]
 for file,ids in [('inputs',['branch','block','day','ticker']),('past',cols+['v']),('params',cols+['rule']),('counts',cols+['rule']),('groups',rows+['axis','key']),('gains',key+['signal']),('decision',['branch','h','signal'])]:
  tail='.csv.gz' if file in ('inputs','past') else '.csv'
  loc=load(D/(file+'608'+tail));ext=load(A/(file+tail))
  print(file,''.join(str(i)+' ' for i in ext.columns))
  if file=='inputs':
   for col in 'deu':
    assert (loc[col].isna()==~loc.ready).all()
    loc[col]=loc[col].fillna('NaT')
  if file=='gains':loc['signal']=loc.signal+'R'
  if file=='params':
   for j in range(4):
    col='b'+str(j)
    assert (loc[col].isna()==loc.rule.map(lambda r:len(DES[r])<=j)).all()
    loc[col]=loc[col].fillna(0.)
   assert abs(loc.set_index(ids).sort_index()['grad']-ext.set_index(ids).sort_index()['grad']).max()<=1e-11
  table(file,loc,ext,ids)
 assert not fail,len(fail)
 print('PASS')
if __name__=='__main__':extra()

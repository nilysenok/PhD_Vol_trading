from base609 import *
def load(filename):
 return pd.read_csv(filename,float_precision='round_trip',dtype={'block':str,'key':str},keep_default_na=False)
key=['branch','block','h']
inputs=key+['ticker']
params=load(D/'params609.csv')
for label,ids in [('profiles',inputs),('lags',key+['v']),('past',inputs+['v']),('params',rows),('counts',inputs+['rule']),('gains',key+['signal']),('groups',rows+['axis','key']),('decision',['branch','h','signal']),('ledger',rows)]:
 tail='.csv.gz' if label=='past' else '.csv'
 loc=load(D/(label+'609'+tail))
 ext=load(A/(('dates' if label=='lags' else label)+tail))
 if label=='profiles':loc=loc.drop(columns='ready').rename(columns={'n':'dates'})
 if label=='params':
  assert max(loc.grad.max(),ext.grad.max())<1.e-9
  print('residual maxima',loc.grad.max(),ext.grad.max())
 if label=='counts':
  dates=loc[rows].merge(params[rows+['dates']],on=rows,how='left',validate='many_to_one').dates
  print('before coefficient support',loc.active.sum(),loc.loc[dates<22,'active'].sum())
  loc.loc[dates<22,'active']=0
 if label=='gains':loc['signal']=loc.signal+'R'
 if label=='ledger':
  assert loc.rule.eq('NA').sum()==54
  assert load(D/'freeze609.csv')[rows].equals(ext[rows])
  ext=ext.drop(columns='sha256')
 table(label,loc,ext,ids)
assert not fail,len(fail)
print('PASS')

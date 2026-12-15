from run712 import *
seal('FREEZE712.txt')
keys=['branch','block','h','channel']
errors=[]
for tag,special in [('summary',[]),('names',['ticker']),('daily',['date']),('gate',[])]:
 own=load(D/(tag+'712.csv')).rename(columns={'missing':'absent',**{r+'_'+k:r+k for r in 'qpr' for k in ('lo','hi')}})
 author=load(P/f'early_712/{tag}.csv')
 k=keys+special
 if tag=='gate':
  k=['h','channel'];pairs=own.set_index(k)
  joined=[]
  for br,y in [('full','2016'),('T2019','2018')]:
   part=pairs[pairs.branch==br]
   check=((4*part.wins>=3*part.n)&(part.names>=9)&(part.outer==1))
   np.testing.assert_equal(check.to_numpy(),part.passed.to_numpy())
   joined.append(part[['wins','outer','names']].add_suffix(y))
  own=pd.concat(joined,axis=1)
  own['passed']=pairs.groupby(level=k).passed.min()
  own=own.reset_index()
 a=own.set_index(k,verify_integrity=True).sort_index()
 b=author.set_index(k,verify_integrity=True).sort_index()
 assert a.index.equals(b.index) and set(a)==set(b)
 print(tag,len(a))
 for col in a:
  if a[col].dtype.kind=='f':
   delta=abs(a[col]-b[col]);print(col,delta.max())
   bad=~np.isclose(a[col],b[col],atol=1.e-12,rtol=0,equal_nan=True)
  else:bad=a[col]!=b[col]
  if bad.any():
   print('FAIL',tag,col,bad.sum(),pd.concat([a[col],b[col]],axis=1)[bad].head())
   errors.append((tag,col))
assert not errors,errors
print('PASS')

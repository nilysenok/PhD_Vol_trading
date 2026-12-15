from pre704 import *
def verify(tag,keys,n):
 def load(p):
  x=pd.read_csv(p,dtype={'block':str},keep_default_na=False,float_precision='round_trip').set_index(keys.split(),verify_integrity=True).sort_index()
  assert len(x)==n
  return x
 x=load(D/(tag+'704.csv'));y=load(P/('early_704/'+tag+'.csv'))
 print(tag,n,flush=True)
 assert set(x)==set(y),set(x)^set(y)
 pd.testing.assert_index_equal(x.index,y.index)
 for c in x:
  if not (x[c]==y[c]).all():print(pd.concat([x[c],y[c]],axis=1)[x[c]!=y[c]].head())
  np.testing.assert_array_equal(x[c],y[c]);print(c,'exact')
if __name__=='__main__':
 frozen('PREFREEZE704.txt')
 verify('support','branch block h ticker',918)
 verify('gate','branch h',6)
 print('PASS')

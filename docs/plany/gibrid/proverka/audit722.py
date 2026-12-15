from pre722 import *
def pair(tag,keys,n):
 def table(path):
  data=load(path).set_index(keys.split(),verify_integrity=True).sort_index()
  assert len(data)==n
  return data
 x=table(D/(tag+'722.csv'));y=table(P/('early_722/'+tag+'.csv'))
 print(tag,n,flush=True)
 assert set(x)==set(y),set(x)^set(y)
 pd.testing.assert_index_equal(x.index,y.index)
 for c in x:
  np.testing.assert_array_equal(x[c],y[c]);print(c,'exact')
if __name__=='__main__':
 frozen('PREFREEZE722.txt')
 pair('support','branch block channel ticker',918)
 pair('gate','branch signal',6)
 assert load(D/'gate722.csv').passed.sum()==6
 print('PASS')

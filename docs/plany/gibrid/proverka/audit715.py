from pre715c import *
def pair(tag,keys,n):
 def table(path):
  data=load(path).set_index(keys.split(),verify_integrity=True).sort_index()
  assert len(data)==n
  return data
 x=table(D/(tag+'715.csv'));y=table(P/('early_715/'+tag+'.csv'))
 print(tag,n,flush=True)
 assert set(x)==set(y),set(x)^set(y)
 pd.testing.assert_index_equal(x.index,y.index)
 for c in x:
  np.testing.assert_array_equal(x[c],y[c]);print(c,'exact')
if __name__=='__main__':
 frozen('PREFREEZE715.txt')
 pair('support','branch block h channel ticker',2754)
 pair('gate','branch h channel',18)
 assert load(D/'gate715.csv').passed.sum()==15
 print('PASS')

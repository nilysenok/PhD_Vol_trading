from run689 import *
def verify_file(name):subprocess.run(['shasum','-a','256','-c',name],cwd=D,check=True)
def load(path):return pd.read_csv(path,dtype={'block':str},float_precision='round_trip')
if __name__=='__main__':
 verify_file('PREFREEZE689.txt');verify_file('SYNTH689.txt')
 for tag,key in [('fit',['branch','block','rule']),('coeff',['branch','block','rule','ticker','h'])]:
  m=load(D/(tag+'689.csv')).set_index(key).sort_index()
  a=load(P/'early_689'/(tag+'.csv')).set_index(key).sort_index()
  assert m.index.equals(a.index) and a.index.is_unique and set(a.columns)==set(m.columns)
  for col in a:
   x=m[col];y=a[col]
   print(tag,col,len(x),abs(x-y).max(),x.isna().sum(),y.isna().sum())
   if col=='complete':np.testing.assert_equal(x.values,y.values)
   elif col=='residual':assert abs(y).max()<1.e-9 and not y.isna().any()
   else:np.testing.assert_allclose(x,y,atol=1.e-11,rtol=1.e-10)
 print('PASS')
if __name__=='__main__':
 k=['branch','block','channel','control']
 a=load(D/'dist689.csv').set_index(k).sort_index()
 b=load(P/'early_689/distance.csv').set_index(k).sort_index()
 assert a.index.equals(b.index)
 assert a.db.min()>1.e-12 and b.maximum.min()>1.e-12
 print('distance',len(a),abs(a.maximum-b.maximum).max(),'min db',a.db.min())
 np.testing.assert_allclose(a.maximum,b.maximum,atol=1.e-11,rtol=1.e-10)
 print('PASS distance')

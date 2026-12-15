from run688 import *
def verify_file(name):subprocess.run(['shasum','-a','256','-c',name],cwd=D,check=True)
def load(path):return pd.read_csv(path,dtype={'block':str},float_precision='round_trip')
if __name__=='__main__':
 verify_file('PREFREEZE688.txt');verify_file('SYNTH688.txt')
 for tag,key in [('fit',['branch','block','rule']),('coeff',['branch','block','rule','ticker','h'])]:
  m=load(D/(tag+'688.csv')).set_index(key).sort_index()
  a=load(P/'early_688'/(tag+'.csv')).set_index(key).sort_index()
  assert m.index.equals(a.index) and a.index.is_unique and set(a.columns)==set(m.columns)
  for col in a:
   x=m[col];y=a[col]
   print(tag,col,len(x),abs(x-y).max(),x.isna().sum(),y.isna().sum())
   if col=='complete':np.testing.assert_equal(x.values,y.values)
   elif col=='residual':assert abs(y).max()<1.e-9 and not y.isna().any()
   else:np.testing.assert_allclose(x,y,atol=1.e-11,rtol=1.e-10)
 print('PASS')

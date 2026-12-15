from run694 import *
def verify_file(name):subprocess.run(['shasum','-a','256','-c',name],cwd=D,check=True)
def load(path):return pd.read_csv(path,dtype={'block':str},float_precision='round_trip')
if __name__=='__main__':
 verify_file('PREFREEZE694.txt');verify_file('SYNTH694.txt')
 for tag,key in [('fit',['branch','block','rule','h','part']),('coeff',['branch','block','rule','ticker','h','part']),('gate',['branch','block','channel','h','mode']),('support',['branch','block','channel','h','ticker','part'])]:
  m=load(D/(tag+'694.csv')).set_index(key).sort_index()
  a=load(P/'early_694'/(tag+'.csv')).set_index(key).sort_index()
  assert m.index.equals(a.index) and a.index.is_unique and set(a.columns)==set(m.columns)
  for col in a:
   x=m[col];y=a[col]
   print(tag,col,len(x),abs(x-y).max(),x.isna().sum(),y.isna().sum())
   if col in ('complete','ndates','npositive'):np.testing.assert_equal(x.values,y.values)
   elif col=='residual':assert abs(y).max()<=1.e-10 and not y.isna().any()
   else:np.testing.assert_allclose(x,y,atol=1.e-9,rtol=1.e-9)
 print('PASS')
if __name__=='__main__':
 k=['branch','block','channel','control']
 a=load(D/'dist694.csv').set_index(k).sort_index()
 b=load(P/'early_694/distance_B.csv').set_index(k).sort_index()
 assert a.index.equals(b.index)
 assert min(a.raw.min(),b.raw.min(),b.maximum.min(),a.maximum.min())>1.e-12
 print('distance',len(a),abs(a.maximum-b.maximum).max(),'min db',a.raw.min())
 np.testing.assert_allclose(a.maximum,b.maximum,atol=1.e-9,rtol=1.e-9)
 np.testing.assert_allclose(a.raw,b.raw,atol=1.e-9,rtol=1.e-9)
 old=load(P/'early_694/distance.csv').set_index(k).sort_index()
 assert old.index.equals(b.index)
 mask=b.index.get_level_values('control').str.endswith('E')
 assert mask.sum()==48 and len(b)==384
 for key in ('raw','maximum'):
  np.testing.assert_equal((old[key]!=b[key]).values,mask)
 for field in ['fit','coeff','gate','support','distance']:
  file='docs/plany/gibrid/early_694/'+field+'.csv'
  assert (repo/file).read_bytes()==subprocess.check_output(['git','show','0605dfdd8:'+file],cwd=D)
 print('PASS 5 original files identical, changes 48 E, all 336 others exact')
 print('PASS distance')

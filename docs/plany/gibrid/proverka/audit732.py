from run732 import *
def verify(tag,keys):
 def table(path):
  a=pd.read_csv(path,dtype={'block':str},float_precision='round_trip')
  return a.set_index(keys.split(),verify_integrity=True).sort_index()
 l,r=table(D/f'{tag}732.csv'),table(P/'early_732'/f'{tag}.csv')
 assert set(l)==set(r) and l.index.equals(r.index)
 cols=SIG if tag=='summary' else []
 pd.testing.assert_frame_equal(l.drop(columns=cols),r.drop(columns=cols),check_like=True,check_dtype=False,check_exact=True)
 for name in cols:
  a=l[name].to_numpy();b=r[name].to_numpy()
  print(name,np.max(abs(a-b)))
  np.testing.assert_allclose(a,b,atol=1.e-14 if name=='N' else 1.e-9,rtol=0.,equal_nan=True)
  for m in (-1,1):np.testing.assert_equal(a*m>1.e-12,b*m>1.e-12)
 print(tag,len(l),'PASS')
if __name__=='__main__':
 subprocess.run(['shasum','-a','256','-c','FREEZE732.txt'],cwd=D,check=True)
 verify('masks','branch block')
 verify('coverage','branch block ticker')
 verify('slots','branch block ticker k')
 verify('summary','branch block ticker part')
 verify('gate','branch part signal')
 print('PASS')

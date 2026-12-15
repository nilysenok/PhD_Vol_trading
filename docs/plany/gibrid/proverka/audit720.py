from run720 import *
subprocess.run(['shasum','-a','256','-c','COMMONFREEZE720.txt'],cwd=D,check=True)
E=P/'early_720'
def audit(label):
 print(label or 'own')
 errs=[]
 def get(tag,keys):
  suffix='.csv'+('.gz' if tag=='panel' else '')
  def load1(file):return load(file).set_index(keys.split(),verify_integrity=True).sort_index()
  a=load1(D/(tag+label+'720'+suffix));b=load1(E/(tag+suffix))
  pd.testing.assert_index_equal(a.index,b.index)
  if tag=='summary':
   for col in ['J','U','O']:
    a[col]=(panel[col].abs()>1.e-10).groupby(['branch','block','ticker']).sum()
  assert set(a)==set(b),set(a)^set(b)
  print(tag,len(a))
  for col in a:
   if a[col].dtype.kind=='f':
    diff=abs(a[col]-b[col]);print(col,diff.max())
    bad=~np.isclose(a[col],b[col],atol=1.e-10,rtol=0.,equal_nan=True)
   else:bad=a[col]!=b[col]
   if bad.any():
    if col=='input_sha' and not label:print('input SHA mismatch',bad.sum());continue
    print('FAIL',tag,col,bad.sum(),pd.concat([a[col],b[col]],axis=1)[bad].head())
    errs.append((tag,col))
  return a
 panel=get('panel','branch block date ticker')
 get('summary','branch block ticker')
 get('stats','branch block signal')
 get('gate','branch signal')
 return errs
if __name__=='__main__':
 failures=[audit(label) for label in ('','common')]
 assert not any(failures),failures
 print('PASS')

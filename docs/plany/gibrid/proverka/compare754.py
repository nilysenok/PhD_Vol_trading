from release754 import *
A=P/'early_754'
seal('FREEZE754.txt')
assert (D/'REPLAY754_0.txt').read_bytes()==(D/'ISSUE754_0.txt').read_bytes()
with (D/'STREAM754_0.txt').open('xb') as log:
 res=subprocess.run(['python3','-W','error','-m','models_v2.gl3v.gibrid.screen754','--check','--release','--stream'],cwd=repo,stdout=subprocess.PIPE,stderr=log)
n=len(res.stdout);sig=hashlib.sha256(res.stdout).hexdigest()
print(res.returncode,n,sig,flush=True)
assert not res.returncode and f'{n} {sig}' in (A/'storage.txt').read_text() and f'PASS {n} {sig}' in (D/'ISSUE754_0.txt').read_text()
pos=0;ledger=load(D/'ledger754.csv')
for i,row in enumerate(ledger.itertuples()):
 if i%45==0:days=ledger.iloc[i:i+45]
 b=pd.Period(row.block)
 assert row.sha256==load(A/'ledger.csv').sha256[i]
for meta,s,f,path,a,_ in dates():
 for k in range(3):
  for l in range(5):
   z=f[:,:,k,l]
   end=pos+z.size*8
   assert res.stdout[pos:end]==z.astype('<f8',copy=False).tobytes()
   pos=end
print('confirmed values',pos//8)
assert pos==n
rows=['branch','block','h','phase','rule']
for tag,keys in [('ledger',rows),('groups',rows+['axis','key']),('decision',['branch','h','phase','rule'])]:
 def data(p):return load(p).set_index(keys,verify_integrity=True).sort_index()
 x=data(D/f'{tag}754.csv');y=data(A/f'{tag}.csv')
 assert set(x)==set(y) and x.index.equals(y.index),(tag,set(x)-set(y),set(y)-set(x))
 for k in x:
  if x[k].dtype.kind=='f':
   a=x[k].values;b=y[k].values
   d=abs(a-b)
   den=np.minimum(abs(a),abs(b))
   print(tag,k,'max abs',d.max(),'relative',np.divide(d,den,out=np.zeros_like(d),where=den>0).max())
   assert (d<=1.e-11*np.minimum(den,1.)).all()
  else:pd.testing.assert_series_equal(x[k],y[k],check_exact=True)
 print(tag,len(x),'confirmed')
print('PASS')

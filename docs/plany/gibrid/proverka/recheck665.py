from run665 import D,P,pd,np,subprocess
assert all(x.endswith('OK') for x in subprocess.check_output(['shasum','-a','256','-c','FREEZE665.txt'],cwd=D).decode().splitlines())
bad=[x for x in (D/'COMPARE665_0.txt').read_text().splitlines() if x.startswith('DIFF')]
assert len(bad)==20 and all("'2015Q2', np.int64(22)" in x and 'cosine' in x for x in bad)
a=pd.read_csv(P/'early_665/support.csv',float_precision='round_trip')
for tag in range(5):
 vals=[x.split() for x in (D/('REDUCTION665_%d.txt'%tag)).read_text().splitlines()]
 assert len(vals)==15
 assert len(set((x[0],x[1]) for x in vals))==15
 err=0
 for signal,mode,ref,recalc,diff in vals:
  v=a[(a.signal==signal)&(a.h==22)&(a.block=='2015Q2')]['cosine'+mode].values
  assert len(v)==2 and (v==float(ref)).all()
  err=max(err,max(abs(v-float(recalc))))
 print(tag,err)
assert err<1.e-14
print('PASS')

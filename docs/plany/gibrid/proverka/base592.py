from audit592 import *
prev=load(P/'early_591/ledger.csv')
frozen=load(D/'freeze592.csv')
counts=0;worst=0;total=0
with gzip.open(P/'early_591/predictions.gz','rb') as gz:
 cursor=0
 for br,block,raw,sub,dates,c in stream():
  axes=axis(raw[raw.date<sub.date.max()])
  ref=np.array([[base(y[:d.searchsorted(s)])[0] for d,y in axes] for s in dates])
  for h in H:
   for j in range(25):
    row=prev.iloc[cursor]
    assert (row.branch,row.block,row.h,row.days)==(br,block,h,len(dates))
    a=np.frombuffer(gz.read(ref.size*8),dtype='<f8').reshape(ref.shape)
    if row.rule=='B':
     assert sha(a)==row.sha256
     assert sha(ref)==frozen[(frozen.branch==br)&(frozen.block==block)&(frozen.h==h)&(frozen.rule=='B')].sha256.item()
     np.testing.assert_allclose(a,ref,rtol=1e-10,atol=1e-14)
     counts+=np.sum(a!=ref);total+=a.size;worst=max(worst,np.max(abs(a-ref)))
    cursor+=1
 assert not gz.read(1)
print('B vs K594 independently',total,'unequal binary64',counts,'worst',worst,'PASS')

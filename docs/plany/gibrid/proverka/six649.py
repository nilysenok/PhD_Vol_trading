from score649 import *
for tag in ['ledger','gains','decomposition']:
 left=load(D/(tag+'649.csv'))
 right=load(P/('early_649/'+tag+'.csv'))
 ids=['branch','block','h']+(['rule'] if tag=='ledger' else ['signal','parent'] if tag=='gains' else ['signal'])
 left=left.set_index(ids).sort_index();right=right.set_index(ids).sort_index()
 assert left.index.equals(right.index)
 for col in left:
  x=left[col];y=right[col]
  if x.dtype.kind!='f':continue
  scale=1.e4 if col in ['rmse','mae'] else 1.e6 if tag!='ledger' else 1.
  print(tag,col,'six decimals unscaled',sum(x.round(6)!=y.round(6)), 'scaled',sum((x*scale).round(6)!=(y*scale).round(6)))

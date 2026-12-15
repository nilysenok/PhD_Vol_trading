from release756 import *
q=load(D/'moments756.csv')
print(q[(q.axis=='all')&q.block.isin(['2016','2018'])].drop(columns=['axis','branch']).to_string(index=False,float_format=lambda x:f'{1.e6*x:.5f}'))
for axis in ['ticker','month']:
 for (blk,g),x in q[q.axis==axis].groupby(['block','signal']):
  print(blk,g,axis,x.positive.sum(),x.stable.sum(),','.join(x[x.positive==1].key),','.join(x[x.stable==1].key))
for (br,g,key),x in q[(q.axis=='all')&q.block.str.contains('Q')].groupby(['branch','signal','key']):
 print(br,g,key,x.positive.sum(),x.stable.sum(),','.join(x[x.positive==1].block),','.join(x[x.stable==1].block))

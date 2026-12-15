from score634 import *
k=['branch','block','h','ticker','signal','kind','state']
p=load(D/'params634.csv').rename(columns=dict(channel='signal',model='kind',z='state',mg='wG',mh='wH',mu='wU',err='gap')).set_index(k).sort_index()
m=load(P/'early_634/params.csv').set_index(k).sort_index()
for v in ['wG','wH','wU']:
 e=(p[v]-m[v]).abs()
 r=e/(1.e-11+1.e-10*m[v].abs())
 i=e.idxmax()
 print(v,'absolute',e.max(),'at',i,'values',p[v].loc[i],m[v].loc[i],'peak tolerance fraction',r.max())
 assert r.max()<=1
print('max gap',p.gap.max(),m.gap.max())
q=load(D/'summary634.csv')
print(q[~q.block.str.contains('Q')])

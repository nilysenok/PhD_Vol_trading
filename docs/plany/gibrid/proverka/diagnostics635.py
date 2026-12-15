from score635 import *
ledger=load(D/'ledger635.csv')
z=ledger.pivot(index=['branch','block','h'],columns='rule',values='loss')
for s in 'PIB':
 controls=RULES[:5]+[s+r for r in 'LEGUC']
 diff=z[controls].sub(z[s+'R'],axis=0)
 print('wins',s,diff[(diff>1.e-10).all(1)].index)
 print('outer',s,(1.e6*diff.loc[diff.index.isin(['2016','2018'],level='block')]).round(4).to_string())
q=load(D/'params635.csv')
print('zero institutional',sum(q.ng==0),'name',sum(q.nu==0),'all',len(q))
print('zero noncold institutional',sum((q.ng==0)&(q.N>0)),'name',sum((q.nu==0)&(q.N>0)))

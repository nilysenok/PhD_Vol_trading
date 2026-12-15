from run755 import *
d=load(D/'support755.csv')
assert d[d.block.isin(['2016','2018'])].joint.min()==1
q=d[(d.branch=='T2019')&d.block.str.contains('Q')]
print('minimum old',q[['train','personal','oldbg','oldplus','oldph']].min().to_dict(),q[q.form!='L'][['oldminus','oldmh']].min().to_dict())
print('minimum current',q[['bg','plus','ph']].min().to_dict(),q[q.form!='L'][['minus','mh']].min().to_dict())
for k in q.form.unique():
 t=q[q.form==k]
 print(k)
 print(t.pivot(index='block',columns=['h','shift'],values='ready').to_string())
 print('dates but too few episodes',len(t[(t.plus>=2)&(t.ph==1)]))
print('L no shift h22')
print(q[(q.h==22)&(q.form=='L')&(q['shift']==0)][['block','n','dates','plus','ph','ready']].to_string(index=False))
print('outer L')
print(d[~d.block.str.contains('Q') & d.form.eq('L')][['block','h','shift','n','dates','plus','ph']].to_string(index=False))

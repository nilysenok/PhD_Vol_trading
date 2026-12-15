from run789 import *
seal('FREEZE789.txt')
d=load('detail789.csv');a=load('annual789.csv');b=load('decision789.csv')
for br,u in d.groupby('branch'):
 t=a[a.branch==br]
 print(br,t.drop(columns=['branch','ticker','year']).sum())
 print(t.groupby('year').sum(numeric_only=True))
 for k,v in u.groupby('rule'):
  print(k,len(v),sum(v.weight<0),sum(v.weight==0),sum(v.weight>0),sum(v.weight.abs()==.5),sum(v.active))
 s=b[(b.branch==br)&~b.block.str.contains('Q')]
 print(s.to_string(index=False,float_format=lambda x:f'{x:.12g}'))
 outer=u[~u.block.str.contains('Q')]
 print(outer.groupby('rule')[['trainvar','testvar','gain']].mean().to_string(float_format=lambda x:f'{x:.12g}'))
 print(outer.pivot(index='ticker',columns='rule',values='gain').to_string(float_format=lambda x:f'{x:.12g}'))
 print(outer.pivot(index='ticker',columns='rule',values='weight').to_string(float_format=lambda x:f'{x:.12g}'))
print(load('gate789.csv').to_string(index=False))

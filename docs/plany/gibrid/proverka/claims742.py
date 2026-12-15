from run742 import D,load,seal,pd,np
seal('FREEZE742.txt')
q=load(D/'moments742.csv')
t=q[q.block.isin(['2016','2018'])]
c=load(D/'coverage742.csv')
print(c.groupby(['branch','block','h']).sum(numeric_only=True).to_string())
print('empty groups',len(q[q.n==0]))
print(t[t.axis=='all'].drop(columns=['branch','axis','key','names']).to_string(index=False,float_format=lambda x:f'{x:.9f}'))
for (b,h,s,ax),x in t[t.axis!='all'].groupby(['block','h','signal','axis']):
 a=x.pivot(index='key',columns='base',values='flag')
 print(b,h,s,ax,(a.R*a.O).sum(),a[a.R*a.O==1].index.tolist())
print(q[(q.axis=='all')&q.block.str.contains('Q')].groupby(['branch','h','signal','base']).flag.sum())

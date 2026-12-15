from run782 import *
from decimal import Decimal
seal('FREEZE782.txt')
a=pd.read_csv('main782.csv',dtype=str);b=load('gate782.csv')
x=pd.read_csv('names782.csv',dtype=str)
for ch in ['X','I']:x[ch]=pd.Series(list(map(int,x[ch])),dtype=object)
for k in ['all','apart','Z']:
 t=b.pivot(index=['h','channel','part'],columns='branch',values=k)
 print(k,'both',t[(t.full!=0)&(t.full==t.T2019)])
 print(b.groupby(['branch'])[k].agg(lambda v:(v!=0).sum()))
 print('count',sum(b[k]!=0))
for i,t in a.iterrows():
 v=x[(x.branch==t.branch)&(x.block==t.block)&(x.h==t.h)&(x.part==t.part)][t.channel]
 assert len(v)==17 and sum(v)==int(t.apart)
 if t.block not in ['2016','2018']:continue
 q=[Decimal(t[k])/(2*int(t['k_'+k])*272*10**24) if int(t['k_'+k]) else None for k in ['all','apart','touch']]
 print(t.block,t.h,t.channel,t.part,t.n,t.k_touch,t.k_apart,*[f'{z:.10f}' for z in q],t.bad,t.Z,sum(v>0),sum(v<0))

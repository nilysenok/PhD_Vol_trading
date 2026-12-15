from run782 import *
from decimal import Decimal
seal('FREEZE782.txt')
a=pd.read_csv('main782.csv',dtype=str)
b=load('gate782.csv')
doc=[t.split() for t in (P/'deep_782/ANALIZ.md').read_text().splitlines()]
def rnd(year,h,ch,part,key='apart'):
 z=a[(a.block==str(year))&(a.h==str(h))&(a.channel==ch)&(a.part==part)].iloc[0]
 v=Decimal(z[key])/(2*int(z['k_'+key])*272*10**24)
 return f'{v:.7f}'.replace('.',',').replace('-','−')
for year in [2016,2018]:
 for h in [1,5,22]:
  want=[str(h),str(year),rnd(year,h,'I','F','all'),rnd(year,h,'I','F'),rnd(year,h,'I','A')]
  print(want,want in doc)
for k in 'IX':
 for q in 'LGJF':
  want=[rnd(y,22,k,q) for y in [2016,2018]]
  print(k,q,want,any(len(l)>=4 and l[0]==k and l[-3]==q and l[-2:]==want for l in doc))
for s in ['all','apart','Z']:
 v=b.pivot(index=['h','channel','part'],columns='branch',values=s)
 print(s,b[s].abs().sum(),((v.full!=0)&(v.full==v.T2019)).sum())
print(b[(b.h==22)&(b.channel=='I')].to_string(index=False))

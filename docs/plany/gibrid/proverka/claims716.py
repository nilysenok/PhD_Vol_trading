from pathlib import Path
import pandas as pd,hashlib,numpy as np,math
doc=Path('../deep_716/ANALIZ.md').read_bytes()
print(hashlib.sha256(doc).hexdigest())
def read(tag):
 a=pd.read_csv(tag+'716.csv',dtype={'block':str},float_precision='round_trip')
 return a[a.branch=='T2019']
m=read('masks');m=m[m.kind=='year']
x=read('decisions').set_index(['channel','h','block'])
r=read('rows');r=r[r.kind=='year']
errors=[]
def check(z,v):
 print(z,v)
 if round(z*1.e6)!=v:errors.append((z,v))
for row in doc.decode().split('```')[1].strip().splitlines()[1:]:
 f=row.replace('−','-').replace(',','.').split()
 if len(f)==6:ch=f.pop(0)
 for j,y in enumerate(['2016','2018']):
  t=x.loc[ch,int(f[0]),y]
  assert t.dlo==t.dhi and t.dpositive==int(f[j+3])
  check(t.dlo,round(float(f[j+1])*1.e6))
for y,t in [('2015',62751),('2017',-18019)]:check(x.loc['V',22,y].dlo,t)
for y,p,q,i,j,n,k,e,f in [('2016',-271970,-40337,'LSRG','MTLR',3910,450,-123274,99423),('2018',-15476,160720,'ALRS','MGNT',3944,486,226875,44467)]:
 w=r[(r.block==y)&(r.h==22)&(r.channel=='S')].set_index('ticker')
 assert w.dlo.idxmin()==i and w.dlo.idxmax()==j
 check(w.dlo.min(),p);check(w.dlo.max(),q)
 assert w.pairs.sum()==n and w[['x0j8','x1j8','x2j8']].sum().sum()==k
 check(x.loc['V',1,y].elo,e);check(x.loc['V',22,y].elo,f)
assert not m[['zero_up','zero_down','zero_zero']].values.any()
assert not m[m.block!='2015'].partial.sum()
for h,t,a in [(1,176,[34,176,53]),(5,112,[18,112,50]),(22,0,[0,0,0])]:
 w=m[(m.block=='2015')&(m.h==h)];assert w.partial.sum()==t
 if h==22:assert w.full.sum()==3866
 for ch,ct in zip('SVA',a):
  z=r[(r.block=='2015')&(r.h==h)&(r.channel==ch)]
  assert z.pairs.sum()-z[[f'x{i}j{j}' for i in range(3) for j in (1,2,4,8)]].sum().sum()==ct
check(x.loc['V',1,'2015'].dlo,-238892);check(x.loc['V',1,'2015'].dhi,-223228)
check(.1*(.05-math.log1p(.05)),121)
check(.25*.1**2,2500)
assert not errors,errors
print('ALL PASS')

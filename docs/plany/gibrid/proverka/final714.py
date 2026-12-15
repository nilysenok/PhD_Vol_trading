from pathlib import Path
import pandas as pd,numpy as np,hashlib
text=Path('../deep_714/ANALIZ.md').read_bytes()
print(hashlib.sha256(text).hexdigest())
x=pd.read_csv('review714.csv',dtype={'block':str},float_precision='round_trip')
a=pd.read_csv('annual714.csv');a=a[a.branch=='T2019']
r=pd.read_csv('rows714.csv',dtype={'block':str},float_precision='round_trip')
r=r[(r.branch=='T2019')&(r.kind=='year')]
x=x[(x.branch=='T2019')&(x.kind=='year')].set_index(['channel','h','block'])
errors=[]
def check(z,target):
 print(z,target)
 if np.rint(z*1.e6)!=target:errors.append((z,target))
for line in text.decode().split('```')[1].strip().splitlines()[1:]:
 f=line.replace('−','-').replace(',','.').split()
 if len(f)==7:ch=f.pop(0)
 row=x.loc[ch,22,f[0]]
 for val,k in zip(f[1:4],['diag','cross','gap']):check(row[k],round(float(val)*1.e6))
 assert [int(f[4]),int(f[5])]==[row.crosspos,row.gappos]
for year,u,v,low,high in [('2016','MGNT','NVTK',27750,42287),('2018','SBER','MOEX',19917,32495)]:
 y=x.loc['S',22,year]
 assert y.gapleft==u and y.gapright==v
 check(y.gapmin,low);check(y.gapmax,high)
 for ch in 'SVA':assert x.loc[ch,1,year].crosspos==17
assert x.loc['V',5,'2018'].diag>0
assert x.loc['V',5,'2018'].crossmax<0 and x.loc['A',5,'2016'].crosspos==7
for yr,expected in zip(['2015','2016','2017','2018'],[47635,-7144,15616,10360]):check(x.loc['S',22,yr].cross,expected)
assert (a.donors==a.changes).all()
b=a[a.year==2015]
assert [b.full.sum(),b.requests.sum(),b.overlap.sum(),b.total.sum(),b.peak.max()]==[3546,4250,192,2576,18]
b=a[a.year>2015]
assert (b.full==b.requests).all() and not b.overlap.any()
for ch,n in zip('SVA',[3734,3044,3297]):
 for yr,k,m in [('2015',3866,n),('2016',3910,3910),('2018',3944,3944)]:
  y=x.loc[ch,22,yr];assert y.pairs==k and y.n==m
for yr,values in [('2016',[985,911,271]),('2018',[950,871,222])]:
 y=x.loc['S',22,yr];assert [y.dx,y.dz,y.both]==values
for ch,t in [('S',[3067,344]),('A',[132,113])]:
 for key,u in zip(['g11','g21'],t):check(x.loc[ch,22,'2018'][key],u)
assert not errors,errors
print('ALL PASS')

from run638 import D,P
import pandas as pd
import hashlib
print(hashlib.sha256((P/'deep_638/ANALIZ.md').read_bytes()).hexdigest())
s=pd.read_csv(D/'fullsupport638.csv')
for (k,h),t in s.groupby(['branch','h']):
 n=4 if k=='full' else 12
 assert len(t)==sum(t.active)==sum(t.second)==n and sum(t.feedback)==n-2
 assert t.loc[~t.feedback,'block'].tolist()==['2015Q1','2015Q3']
 assert t.loc[t.block=='2015Q1','train'].item()==0
 row=t.loc[t.block=='2015Q3'].iloc[0]
 assert row['train']=={1:117,5:109,22:75}[h] and row.current==0 and row.lowest>0
d=pd.read_csv(D/'diag638.csv')
z=d[d.active==0].sort_values('h')
assert len(d)==204 and len(z)==3 and (z.ticker=='LSRG').all() and (z.block=='2015Q3').all()
assert z.iloc[:,3:].values.tolist()==[[65,40,17,8,0,0],[61,38,17,8,0,0],[44,24,9,4,0,0]]
assert 9*4<44 and (d.active==d.both).all()
print('PASS')

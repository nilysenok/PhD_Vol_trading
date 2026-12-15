import pandas as pd,hashlib
from pathlib import Path
assert Path('PREFREEZE630.txt').exists()
for f in ('../early_630/support.csv','../deep_630/ANALIZ.md'):
 print(f,hashlib.sha256(Path(f).read_bytes()).hexdigest())
k=['branch','block','h']
x=pd.read_csv('support630.csv').rename(columns={'dates':'training','active':'available','pairs':'transitions','transitions':'aux','second':'eligible','prior':'training_days','opened':'personal','feedback':'active'}).set_index(k,verify_integrity=True).sort_index()
y=pd.read_csv('../early_630/support.csv').set_index(k,verify_integrity=True).sort_index()
for c in y.columns:x[c]=x[c].astype('int64')
pd.testing.assert_frame_equal(x[y.columns],y,check_exact=True)
assert len(y)==48 and (y.available==1).all() and (y.eligible==1).all()
assert ((y.training_days.ge(22)&y.personal.ge(1))==y.active).all()
for br,n in [('full',4),('T2019',12)]:
 b=x.loc[br]
 assert b.groupby(level='h').active.sum().tolist()==[n-1,n-1,n-2]
 assert b.loc['2015Q1'].training_days.tolist()==[0]*3
 assert b.loc['2015Q2'].training_days.tolist()==[42,38,21]
 assert b.loc[('2015Q2',22),'personal']==39
 assert b.xs(22,level='h').training_days.tolist()[:4]==[0,21,60,104]
print('PASS',len(y),len(y.columns),len(y)*len(y.columns),'fields')
print(y.groupby(level=['branch','h']).active.agg(['count','sum']))

from run781 import *
seal('FREEZE781.txt')
a=pd.read_csv('main781.csv',dtype=str);b=load('gate781.csv')
for col in ['R','C']:a[col]=pd.Series(list(map(int,a[col])),dtype=object)
for col in ['n','T','J','TJ','Z','days','min_n','h']:a[col]=a[col].astype(int)
names=pd.read_csv('names781.csv',dtype=str)
names['TJ']=names.TJ.astype(int);names['h']=names.h.astype(int)
assert names.groupby(['branch','block','h','channel']).TJ.sum().equals(a.set_index(['branch','block','h','channel']).TJ.sort_index())
print(b[(b.channel=='X')|(b.channel=='I')].to_string(index=False))
for k in 'RCZ':
 t=b.pivot(index=['h','channel'],columns='branch',values=k)
 print(k,'both',t[(t.full!=0)&(t.full==t.T2019)])
 print(b.groupby(['branch','h'])[k].agg(lambda v:(v!=0).sum()))
for key,t in a[a.block.isin(['2016','2018'])].groupby(['block','h']):
 print(key,'all',sum(t.Z!=0),'different',sum(t.R.map(sign)!=t.C.map(sign)),'L',list(t.loc[(t.Z!=0)&~t.channel.isin(['X','I']),'channel']))
 for row in t[t.channel.isin(['X','I'])].itertuples():
  print(row.channel,row.n,row.days,row.R/(row.n*272*10**24),row.C/(row.n**2*272*10**24),row.T,row.J,row.TJ,row.Z)
print(a[a.block.isin(['2016','2018'])&(a.h==22)].to_string(index=False))

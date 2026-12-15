from base612 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('dates',k+['s']),('params',rows),('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal']),('ledger',rows)]:
 a=load(D/(('windows' if tag=='dates' else tag)+'612.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='dates':
  a=a.rename(columns={'middle':'mid'})
 if tag=='params':
  assert (abs(a.set_index(rows).grad-b.set_index(rows).grad)<=1e-11).all()
 if tag=='gains':
  a.signal+='R'
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
a=load(D/'budget612.csv')
b=load(A/'budget.csv')
table('budget',a,b,rows)
for t in a,b:
 mx=t.loc[~t.rule.str.endswith('G'),'deviation'].max()
 print('budget max',mx,'G max',t.loc[t.rule.str.endswith('G'),'deviation'].max())
 assert mx<=1e-10
old=load(D/'support612.csv')
rows=[]
for branch,year in [('full',2016),('T2019',2018)]:
 raw=read(year);axes=axis(raw)
 for b in blocks(year)[1:-1]:
  days=np.unique(raw.loc[raw.date.between(b.start_time,b.end_time),'date'].to_numpy(dtype='datetime64[D]'))
  for h in H:
   ok=[]
   for ds,y in axes:
    ids=np.flatnonzero((ds>=days[0])&(ds<=days[-1]))
    ok.extend(ds[ids[:-h]][(y[ids[h:]]>0)&(common(axes).searchsorted(ds[ids[:-h]])>=44)])
   rows.append(dict(branch=branch,block=str(b),h=h,ready=len(set(ok)),positives=len(ok)))
t=pd.DataFrame(rows).merge(old,on=k+['positives'],validate='one_to_one')
assert len(t)==len(old)==48
table('support',t.rename(columns={'dates':'training','active':'available'}).drop(columns=['rows','positives']),load(A/'support.csv'),k)
assert not fail,len(fail)
print('PASS')

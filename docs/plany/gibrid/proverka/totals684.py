from pre684 import *
def get(path):return pd.read_csv(path,dtype={'block':str},float_precision='round_trip')
ours=get(D/'base684.csv').set_index(key).sort_index()
ref=get(D.parent/'early_684/support.csv').set_index(key).sort_index()
assert ours.index.equals(ref.index) and set(ours)==set(ref)
for k in ours:
 d=abs(ours[k]-ref[k])
 print(k,len(d),d.max())
 assert (d<=(0 if k in ['n','high'] else 1.e-9*(1+abs(ours[k])))).all()
s=get(D/'sensitivity684.csv');c=get(D/'cuts684.csv')
for t in (s,s.drop_duplicates(['block','h','ticker','coef'])):
 d=t.drop_duplicates(['block','h','branch'])
 print('blocks',len(d),'days',d.dates.sum(),'ticker-days',d.dates.sum()*17,'coef-days',t.dates.sum(),'diagnostics',t.dates.sum()*3,'records',len(t))
 print(t[['Sflip','Vflip','Aflip']].sum())
 print(t.groupby('coef')[['Sflip','Vflip','Aflip']].sum())
 print('A absolute median',t.Aabs.median(),'interaction',t.interaction.max(),'centre',t.centre.max())
for y,t in s[(s.h==22)&~s.block.str.contains('Q')].groupby('block'):
 print(y, t[t.Vflip==1].ticker.tolist(),t.groupby('ticker')[['Sflip','Vflip','Aflip']].max().sum())
for y,g in s[s.block.str.contains('Q')&(s.h==22)].groupby('branch'):
 t=g.groupby(['ticker','coef'])[['Sflip','Vflip','Aflip']].sum()
 print(y,(t>0).sum(),(t==g.block.nunique()).sum())
print('PASS')

from pre684 import *
t=pd.read_csv(D/'sensitivity684.csv',dtype={'block':str},float_precision='round_trip')
flags=['Sflip','Vflip','Aflip']
assert (t[flags]>=-1).all().all()
print('undefined',(t[flags]==-1).sum())
for y in [True,False]:
 a=t[t.block.str.contains('Q')!=y]
 for group in [['branch','h'],['branch','h','coef']]:
  q=a if len(group)==2 else a[a.h==22]
  g=q.groupby(group);r=g[flags].sum()
  r['n']=g.size();r['median']=g.Aabs.median();r['interaction']=g.interaction.max();r['centre']=g.centre.max()
  print(y,r.to_string(float_format='%.10g'))
 if not y:continue
 a=a[a.h==22]
 print(a.groupby(['coef'])[flags].sum())
 for k,d in a.groupby(['block','coef']):
  print(k,d.groupby(flags).size().to_dict())
  for w,u in [('Sflip','Aflip'),('Vflip','Aflip')]:
   print(w,'only',list(d[(d[w]==1)&(d[u]==0)].ticker),'A only',list(d[(d[w]==0)&(d[u]==1)].ticker))
r=t[t.block.str.contains('Q')]
x=r[r.branch=='full'].drop(columns='branch').reset_index(drop=True)
p=r[(r.branch!='full')&r.block.isin(x.block)].drop(columns='branch').reset_index(drop=True)
pd.testing.assert_frame_equal(x,p,check_exact=True)
print('repeat',len(x))
print('PASS')

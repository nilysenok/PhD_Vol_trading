from run822B import *
def read(name):return load(D/(name+'822.csv'))
def pick(t):return t[(t.rule=='R')&(t.base=='L_J')]
a=read('totals');a=a[~a.block.str.contains('Q')]
print(pick(a)[['block','h','Smass','Jmass','Amass']].to_string(float_format=lambda n:f'{n:.7f}'))
print(read('gate').groupby('branch').wins.max())
print(a[a.h==22][['block','base','rule','Smass','Jmass','Amass','N']].to_string(float_format=lambda n:f'{n:.10f}'))
for year in ('2016','2018'):
 def sel(t):return pick(t[(t.block==year)&(t.h==22)])
 t=sel(a).iloc[0]
 d=sel(read('days')).reset_index(drop=True)
 print(year,t.H/t.Smass,np.sqrt(t.perm),t.N,t.Sone,t.Sspan,t.Jspan,len(d),sum(d.S>0),d.date[d.S.idxmax()],d.S.max())
 for k in 'SJA':
  end=d[k].rolling(27).sum().idxmax()
  print(k,d.date[end-26],d.date[end],d.A.sum()-sum(d.A[end-26:end+1]))
 f=sel(read('influence'))
 print(f.S.min(),f[f.ticker=='LSRG'].J.tolist())
 q=sel(read('yearpart'))
 print(q[q.month.str.endswith(('04','08'))].to_string(float_format=lambda n:f'{n:.9f}'))
for name in ['RUN','RECHECK']:
 for line in (P/'deep_822'/(name+'.txt')).read_text().splitlines()[-5:]:
  file,count,h=line.split()
  buf=(P/'early_822'/(file+'.csv')).read_bytes()
  assert int(count)==len(buf.splitlines())-1 and hashlib.sha256(buf).hexdigest()==h
 print(name,'PASS')

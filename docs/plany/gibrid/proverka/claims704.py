from pre704 import *
a=pd.read_csv(D/'support704.csv',dtype={'block':str})
g=pd.read_csv(D/'gate704.csv')
for branch,wins,counts in [('full',[2,3,3],[2,2,1]),('T2019',[10,11,11],[12,12,12])]:
 x=a[a.branch==branch];b=x[(x.block=='2015Q2')&(x.h==1)]
 assert len(b)==17 and b.n.sum()==385 and b.n1.sum()==2
 assert set(b.loc[b.n1>0,'ticker'])=={'IRAO','MTLR'}
 assert b.loc[b.parent_d1==1].set_index('ticker').parent_n.to_dict()=={'IRAO':384,'MTLR':361}
 assert b.parent_d1.eq(2).sum()==15 and b.active.sum()==15
 assert b.parent_dates.min()==24 and b.usable.min()==43 and b.n.min()==1
 for h in (5,22):
  z=x[(x.block=='2015Q2')&(x.h==h)]
  assert z.parent_dates.min()==22 and z.parent_d1.min()>=2
 assert list(x[~x.block.str.contains('Q')].groupby('h').reliable.sum())==counts
 assert list(g[g.branch==branch].wins)==wins
assert g.outer.sum()==6 and g.passed.sum()==5
log=(P/'deep_704/check_704.txt').read_text()
assert '12 passed' in log and log.strip().endswith('STOP')
for tag in ('support','gate'):
 assert tag+' '+hashlib.sha256((P/('early_704/'+tag+'.csv')).read_bytes()).hexdigest() in log
print(hashlib.sha256((P/'deep_704/ANALIZ.md').read_bytes()).hexdigest(),'PASS')

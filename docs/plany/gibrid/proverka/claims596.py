"""K599 ANALIZ. Frozen independent outputs only, no source imports."""
import pandas as pd
from pathlib import Path
D=Path(__file__).resolve().parent
def read(k):return pd.read_csv(D/(k+'596.csv'),float_precision='round_trip',dtype={'block':str,'key':str})
t=' '.join((D.parent/'deep_596/ANALIZ.md').read_text().split())
l=read('ledger');g=read('groups');z=read('gains');p=read('params');r=read('decision')
assert len(l)==1188 and l.days.sum()*17==1694220 and len(p)==18360 and len(z)==162
assert len(r)==18 and r.passed.sum()==0 and not r.loc[r.h==22,'wins'].any()
a=r[(r.signal=='Z')&(r.h==1)]
assert a.outer.all() and a.loc[a.branch=='T2019','names'].item()==7 and a.loc[a.branch=='T2019','wins'].item()==1
bad=p[(p['rank']<p[['b'+str(k) for k in range(12)]].notna().sum(1))]
assert len(bad)==40 and p.n.min()==34 and (bad.ticker=='MTSS').all() and (bad.h==22).all() and (bad.block=='2015Q1').all()
def fmt(v,k=6):return ('%.*f'%(k,v)).replace('.',',').replace('-','−')
issues=[]
def check(s):
 if s not in t:issues.append(s)
def near(v,n,k=6):
 if abs(v-n)>.5*10**(-k):issues.append((v,n,k))
for q in 'B XP RW RP RZ RD RJ RK YP YZ YD'.split():
 x=l[(l.h==22)&(l.rule==q)].set_index('block')
 check(q+' '+' '.join(fmt(x.loc[y,'loss']) for y in ['2016','2018']))
for i,y in enumerate(['2016','2018']):
 x=l[(l.h==22)&(l.block==y)].set_index('rule')
 for q in ['XP','RZ']:
  check(y+' '+q+' '+fmt(1e4*x.loc[q,'rmse'])+' '+fmt(1e4*x.loc[q,'mae']))
 u=g[(g.block==y)&(g.h==22)&(g.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 zz=z[z.block==y].set_index(['h','signal'])
 for k in 'PZD':
  assert x.loc['Y'+k,'loss']>x.loc['R'+k,'loss']>x.loc['RW','loss']>x.loc['XP','loss']
  a=zz.loc[(22,k)]
  assert a.revision>0 and a.residual<0 and a.gain<0 and a.missing==0
  check(k+' '+' '.join(fmt(1e6*a[s],3) for s in ['revision','residual','gain']))
  f=u['R'+k]-u.XP
  print(y,k,'x1e6',list(a[['revision','residual','gain']]*1e6),'months',sum(f['month']<0),'names',sum(f['ticker']<0),'t',f['t'].to_dict())
  assert sum(f['month']<0)==4 and sum(f['ticker']<0)==[6,3][i]
  assert (f['t']>0).all() if i else f['t']['1']<0
  if k=='Z' and i:
   near(f['ticker']['MTLR'],.000082);near(f['month']['2018-03'],.000165)
  if k=='Z' and not i:
   near(f['month']['2016-11'],-.000051);near(f['month']['2016-05'],.000044)
 near(zz.loc[(1,'Z'),'gain'],[.0000295,.0000293][i],7)
 if i:
  near(zz.loc[(1,'Z'),'best_s'],.000035,7)
  near(zz.loc[(5,'Z'),'revision'],.000004,7)
  near(zz.loc[(5,'Z'),'residual'],-.0000632,7)
 print(y,zz.loc[[(1,'Z'),(5,'Z')]].to_string())
print('discrepancies',issues)
assert not issues
print('PASS')

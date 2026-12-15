"""Review600: docs, inventories and published aggregates only."""
from pathlib import Path
import csv,hashlib,math,re
from urllib.parse import urlparse
import pandas as pd
R=Path(__file__).resolve().parents[1]
text=(R/'review_600/REVIZIYA.md').read_text()
def read(p):return pd.read_csv(R/p,float_precision='round_trip')
with (R/'review_600/inventory.csv').open() as fh:
 rows=list(csv.DictReader(fh))
assert [int(x['round']) for x in rows]==list(range(1,601))
for a,b in [('document','sha256'),('card','card_sha256')]:
 n=0
 for row in rows:
  if not row[a]:assert not row[b];continue
  q=(R/row[a]).resolve();assert q.is_relative_to(R.resolve()) and q.suffix=='.md'
  assert re.fullmatch('[0-9a-f]{64}',row[b]) and hashlib.sha256(q.read_bytes()).hexdigest()==row[b],(row['round'],a,row[a])
  n+=1
 print('INVENTORY',a,n,'references',len({x[a] for x in rows if x[a]}),'distinct; all SHA PASS')
assert all(not x['card'] for x in rows[:500]) and all(x['card'] for x in rows[500:])
with (R/'review_500/arch/inventory.csv').open() as fh:
 old={int(x['n']):x['report'] for x in csv.DictReader(fh)}
assert all(rows[n-1]['document']==old[n] for n in range(1,501))
print('COVERAGE1..600 exact;first500 report mapping preserved;last100 cards hashed')
links=re.findall(r'\]\(([^)]+)\)',text);local=[];external=[]
for link in links:
 if urlparse(link).scheme:
  assert urlparse(link).scheme=='https' and urlparse(link).netloc;external.append(link)
 else:
  p=(R/'review_600'/link.split('#')[0]).resolve();assert p.is_relative_to(R.resolve()) and p.exists(),link;local.append(link)
print('LINKS',len(local),'local exist;',len(external),'external syntax only, no network')
g=read('review_500/arch/groups.csv');v=g[(g['first']==150)&(g['last']==500)].iloc[0]
assert (int(v['count']),int(v.full3),int(v.t1),int(v.t5),int(v.t22))==(1053,1013,0,0,0)
r=read('g006/reserve/r1/roster.csv');assert len(r)==1053 and r.digest.nunique()==983
k=read('g006/reserve/r1/rank.csv')
for matrix,value in [('X','29.00'),('D','14.91')]:
 x=k[(k.period=='all')&(k.subset=='all')&(k.matrix==matrix)&(k.kind=='R')];assert len(x)==1 and f'{x.participation.iloc[0]:.2f}'==value
tr=read('g006/reserve/r1/transfer.csv');assert f'{100*float(tr[tr.matrix=="D"].fraction.iloc[0]):.2f}'=='15.55'
g=read('g006/reserve/r1/groups.csv');sh=g[g.axis=='shock'];assert int(sh[sh.key!='rest'].n.sum())==114
assert f'{sh.H.sum():.6f}'=='0.177863'
bound=sh[sh.key!='rest'].H.sum()+sh[sh.key=='rest'].B.sum();assert f'{bound:.6f}'=='0.314129'
print('ARCH500/R1 counts,ranks,trace and oracle restricted bounds PASS')
s=read('g006/significance/r152/summary.csv')
for h,pv,share in [(5,'0.11639','38'),(22,'0.19699','36')]:
 x=s[(s.h==h)&(s.period=='full')].iloc[0]
 assert f'{x.p2:.5f}'==pv and f'{100*x.max_share:.0f}'==share
x=s[(s.h==22)&(s.period=='full_bez2022')].iloc[0];assert f'{x.p2:.5f}'=='0.05290'
print('SIGNIFICANCE published p and concentration PASS')
# 600 is aggregate consistency only: not independent verification of its raw calculation.
l=read('early_600/ledger.csv');annual=l[l.block.astype(str).isin(['2016','2018'])]
center=[];other=[]
for key,d in annual.groupby(['branch','block','signal']):
 assert set(d['shift'])==set(range(-1,17))
 own=float(d[d['shift']==0].mse.iloc[0])
 assert max(abs(d.margin-(d.mse-own)))<1e-14
 center.append(float(d[d['shift']==-1].margin.iloc[0]));other.append(float(d[d['shift']>0].margin.min()))
assert len(center)==6 and sum(x>0 for x in center)==3 and min(other)>0
b=read('early_600/boot.csv');d=read('early_600/drop.csv')
for key,x in b.groupby(['branch','block','signal']):assert x.gain.quantile(.025)<0
for key,x in d.groupby(['branch','block','signal']):assert x.center.min()<0
assert len(b.groupby(['branch','block','signal']))==6
assert len(d.groupby(['branch','block','signal']))==6
print('600 six aggregate contrasts,bootstrap lower andworstdate signs PASS; separate raw audit not run here')
# Pure synthetic identities, no empirical inputs.
def loss(y,f):return y/f-math.log(y/f)-1
muA=3.;mus=[2.,4.];ys=[[1.,3.],[2.,6.]];f=3.4;fs=[2.2,3.8]
gain=sum((loss(y,f)-loss(y,fs[j]))/4 for j in range(2) for y in ys[j])
ideal=math.log(muA)-sum(math.log(m)/2 for m in mus)
assert abs(gain-(ideal+loss(muA,f)-sum(loss(m,fs[j])/2 for j,m in enumerate(mus))))<1e-14
for mu,F,G in [(2.,1.5,2.4),(4.,5.,3.)]:assert abs(loss(mu,F)-loss(mu,G)-(mu*(1/F-1/G)+math.log(F/G)))<1e-14
for p,nu in [(.2,.3),(.7,.8),(.2,.8)]:
 lo=max(0.,p+nu-1);hi=min(p,nu);last=-math.inf
 for j in range(1,100):
  z=lo+(hi-lo)*j/100
  odds=z*(1-p-nu+z)/((p-z)*(nu-z))
  assert odds>last;last=odds
  derivative=1/z+1/(1-p-nu+z)+1/(p-z)+1/(nu-z);assert derivative>0
 z=p*nu;assert abs(z*(1-p-nu+z)/((p-z)*(nu-z))-1)<1e-14
 a,b=1.,5.;F=a+(b-a)*p
 pred1=a+(b-a)*z/nu;pred0=a+(b-a)*(p-z)/(1-nu)
 assert abs(nu*pred1+(1-nu)*pred0-F)<1e-14 and abs(pred1-F)<1e-14 and abs(pred0-F)<1e-14
print('SYNTHETIC conditionalrisk identities,benefit formula,odds monotonicity andmeanpreservation PASS')
initial=(R/'proverka/COMPARE600_INITIAL.txt').read_text()
assert 'PASS972 own and primary frozen vectors/hashes' in initial
print('PASS inventory and published facts; separate INITIAL numerical PASS recorded')

for path in ('review_600/REVIZIYA.md','review_600/inventory.csv'):
 print('SHA256',path,hashlib.sha256((R/path).read_bytes()).hexdigest())

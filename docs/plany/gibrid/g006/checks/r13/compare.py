"""Output-only comparison after independent ledger/decision freeze."""
from pathlib import Path
from fractions import Fraction
import hashlib,json
import numpy as np
import pandas as pd
HERE=Path(__file__).parent;OWN=HERE/'calc0';OTHER=HERE.parents[1]/'reserve/r13/out'
assert (OWN/'manifest.csv').exists(), 'own full result must be frozen before author IO'
assert 'OWN_LEDGER_AND_DECISION_FROZEN' in (HERE/'run0.log').read_text()
records=[]
def load(p):return pd.read_csv(p,float_precision='round_trip',keep_default_na=False)
def check(what,a,b,keys,fields,exact=False):
 assert not a.duplicated(keys).any(),what+' own duplicates'
 assert not b.duplicated(keys).any(),what+' other duplicates'
 aa=a.set_index(keys).sort_index();bb=b.set_index(keys).sort_index()
 assert aa.index.equals(bb.index),(what,'keys',len(aa),len(bb),aa.index.difference(bb.index).tolist()[:2],bb.index.difference(aa.index).tolist()[:2])
 count=0;maximum=0.
 for f in fields:
  x,y=aa[f],bb[f]
  if f in ('S','mu_exact','H'):
   different=[(k,u,v) for k,u,v in zip(aa.index,x,y) if (Fraction(str(u)) if u not in ('','None') else None)!=(Fraction(str(v)) if v not in ('','None') else None)]
   assert not different,(what,f,different[:3])
  else:
   xx=pd.to_numeric(x,errors='coerce');yy=pd.to_numeric(y,errors='coerce')
   numeric=bool((x.eq('')|xx.notna()).all() and (y.eq('')|yy.notna()).all())
   if numeric:
    blankx=x.eq('');blanky=y.eq('');assert blankx.equals(blanky),(what,f,'blank')
    xx=x.map(lambda v:float(v) if v!='' else float('nan'));yy=y.map(lambda v:float(v) if v!='' else float('nan'));diff=abs(xx-yy);maximum=max(maximum,float(diff.max()) if len(diff) else 0.)
    bad=(diff>0) if exact else diff>1e-12
    assert not bad.any(),(what,f,'max',diff.max(),'first',aa.index[bad][0],x[bad].iloc[0],y[bad].iloc[0])
   else:
    sx=x.astype(str).str.replace(' 00:00:00','',regex=False);sy=y.astype(str).str.replace(' 00:00:00','',regex=False)
    bad=sx!=sy;assert not bad.any(),(what,f,aa.index[bad][0],sx[bad].iloc[0],sy[bad].iloc[0])
  count+=len(aa)
 records.append(dict(table=what,rows=len(aa),fields=len(fields),compared=count,max_abs=maximum));print(what,len(aa),count,maximum,flush=True)

snap=[dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(OTHER.glob('*.csv'))]
pd.DataFrame(snap).to_csv(HERE/'author_SHA_before_comparison.csv',index=False)
base=['branch','block','h','ticker','date']
for file,fields,exact in [
 ('forecasts.csv',['E5','E22','E63','U','A','TA','B','TB','C','TC'],True),
 ('codes.csv',['E5','E22','E63','U','A','TA','B','TB','C','TC','N','k','H','supported','candidate','stable','kept','mask','control'],True),
 ('labels.csv',['tp','rv','status'],True)]:
 a,b=load(OWN/file),load(OTHER/file)
 if file=='codes.csv':
  a['candidate']=a.candidate&a.supported
  a['nondegenerate']=a.control
  a['control']=a['mask']
  a['mask']=[int(N)>0 and int(N)*int(H)<int(K)*2**256 for N,K,H in zip(a.N,a.k,a.H)]
  a.to_csv(HERE/'aligned_codes.csv',index=False)
 check(file,a,b,base,fields,exact)
a,b=load(OWN/'history.csv'),load(OTHER/'history.csv');check('history',a,b,['branch','ticker','date'],['d','old','X','Xp','M','Mp','donors','n_donors','ok'],True)
a,b=load(OWN/'params.csv'),load(OTHER/'params.csv')
from model import marginal,conditional
from fractions import Fraction as Q
expanded=[];pk=['branch','block','h','ticker','excluded']
for key,g in a.groupby(pk,sort=False):
 sums={};u=g.loc[g.rule.eq('U')].iloc[0]
 for r in g.loc[g.rule.ne('U')].to_dict('records'):
  kk=(r['rule'],int(r['x'])) if r['z']=='' else (r['rule'],int(r['x']),int(r['z']))
  sums[kk]=(int(r['n']),Q(r['S']))
 m=dict(n=int(u['n']),total=Q(u['S']),mu=Q(u['mu_exact']) if u['mu_exact'] not in ('','None') else None,sums=sums)
 def emit(rule,x='',z='',n=0,S=Q(0),mu=None):
  expanded.append(dict(zip(pk,key),rule=rule,x=str(x),z=str(z),n=n,S=str(S),mu_exact=str(mu) if mu is not None else '',mu=float(mu) if mu is not None else ''))
 emit('U',n=m['n'],S=m['total'],mu=m['mu'])
 for own,var in [('X','A'),('Xp','TA'),('M','B'),('Mp','TB')]:
  for x in (-1,0,1):
   for z in ((-1,0,1) if own in ('M','Mp') else ('',)):
    kk=(own,x) if z=='' else (own,x,z);n,S=sums.get(kk,(0,Q(0)))
    mu=(marginal(m,x,own) if z=='' else conditional(m,x,z,own)) if m['n'] else None
    emit(var,x,z,n,S,mu)
a=pd.DataFrame(expanded);a.to_csv(HERE/'aligned_params.csv',index=False,float_format='%.17g')
check('params',a,b,pk+['rule','x','z'],['n','S','mu_exact','mu'],False)
a,b=load(OWN/'R13_EARLY_LEDGER.csv'),load(OTHER/'R13_EARLY_LEDGER.csv')
fields=[f for f in ['m17','day','within','P','J','D0','residual','gain','harm','concentration','attempts','full_openings','test2019_openings'] if f in b]
check('ledger',a,b,['branch','block','h','kind','rule','ticker'],fields,False)
for f in ['sign_m17','sign_day','sign_within','sign_P','sign_J','sign_D0','sign_residual','sign_gain','sign_harm']:
 if f in b:check('ledger_'+f,a[a.kind.ne('loss')],b[b.kind.ne('loss')],['branch','block','h','kind','rule','ticker'],[f],True)
a,b=load(OWN/'dates.csv'),load(OTHER/'dates.csv');check('date_contributions',a,b,['branch','block','h','rule','tp'],['gain'],False)
pd.DataFrame(records).to_csv(HERE/'comparison.csv',index=False)
print('PASS',sum(r['compared'] for r in records),flush=True)

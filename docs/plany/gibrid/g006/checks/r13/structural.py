"""Output-only support audit; re-read same two authorized early projections."""
from pathlib import Path
from fractions import Fraction as Q
import hashlib
import pandas as pd
from model import *
from inputs import HERE,read
from audit import blocks
OWN=HERE/'calc0';OTHER=HERE.parents[1]/'reserve/r13/out'
assert (OWN/'manifest.csv').exists()
parameters=pd.read_csv(OWN/'params.csv',dtype=str,keep_default_na=False)
ss=pd.read_csv(OWN/'support.csv',keep_default_na=False)
code=pd.read_csv(HERE/'aligned_codes.csv',keep_default_na=False)
maturity=[];calibration=[];support=[];inputs=[]
for year in (2016,2018):
 raw,meta=read(f'{year}-12-31',True);inputs.append(meta);axes,recs=build(raw);lab=attach(axes,recs);branch=f'E{year}'
 for block,cut,stop in blocks(year):
  print('STRUCTURE',branch,block,flush=True)
  for name in NAMES:
   pp=parameters[(parameters.branch==branch)&(parameters.block==block)&(parameters.ticker==name)]
   models={}
   for exclusion,g in pp.groupby('excluded',sort=False):
    sums={};u=g[g.rule=='U'].iloc[0]
    for r in g[g.rule!='U'].to_dict('records'):
     kk=(r['rule'],int(r['x'])) if r['z']=='' else (r['rule'],int(r['x']),int(r['z']))
     sums[kk]=(int(r['n']),Q(r['S']))
    models[exclusion]=dict(n=int(u['n']),total=Q(u['S']),mu=Q(u.mu_exact) if u.mu_exact!='None' else None,sums=sums)
   full=models.pop('all');rowss=ss[(ss.branch==branch)&(ss.block==block)&(ss.ticker==name)].iloc[0]
   bundle=dict(full=full,deleted=models,N=int(rowss.N),k=int(rowss.k));tr=[]
   base=dict(branch=branch,block=block,h=22,ticker=name)
   for r in lab[name]:
    if r['tp']>=cut:continue
    status='break' if name=='IRAO' and r['tp']==BAD else ('ok' if r['ok'] else 'unavailable')
    maturity.append(dict(base,date=r['date'],tp=r['tp'],status=status))
    if status!='ok':continue
    tr.append(r);p=core(bundle,r)
    calibration.append(dict(base,date=r['date'],tp=r['tp'],A=p['codes']['A'],B=p['codes']['B'],supported=p['supported'],candidate=p['supported'] and p['candidate'],stable=p['stable']))
   local=calibration[-len(tr):] if tr else []
   assert sum(r['candidate'] for r in local)==bundle['N'];assert sum(r['stable'] for r in local)==bundle['k']
   c=code[(code.branch==branch)&(code.block==block)&(code.ticker==name)]
   rr=[r for r in recs[name] if cut<=r['date']<stop]
   candidates=int(c.candidate.sum());kept=int(c.kept.sum());control=int(c.control.sum())
   support.append(dict(base,n=len(tr),active=full['n']>=22,quarters=len(models),first_t=min((r['date'] for r in tr),default=''),last_t=max((r['date'] for r in tr),default=''),first_v=min((r['tp'] for r in tr),default=''),last_v=max((r['tp'] for r in tr),default=''),N=bundle['N'],k=bundle['k'],nondegenerate=0<bundle['k']<bundle['N'],threshold=str(bundle['k']*(1<<256)),calls=len(c),eligible=sum(r['ok'] for r in rr),candidates=candidates,kept=kept,control=control,rate_C=kept/candidates if candidates else '',rate_TC=control/candidates if candidates else '',rate_gap=(kept-control)/candidates if candidates else ''))
for f,rows in [('maturity.csv',maturity),('calibration.csv',calibration),('support.csv',support),('repeated_input_SHA.csv',inputs)]:pd.DataFrame(rows).to_csv(HERE/f,index=False,float_format='%.17g')
# Local comparison does not import comparator, which executes its own top level.
checks=[]
for f,keys in [('maturity.csv',['branch','block','h','ticker','date']),('calibration.csv',['branch','block','h','ticker','date']),('support.csv',['branch','block','h','ticker'])]:
 a=pd.read_csv(HERE/f,dtype=str,keep_default_na=False).set_index(keys).sort_index();b=pd.read_csv(OTHER/f,dtype=str,keep_default_na=False).set_index(keys).sort_index();assert a.index.equals(b.index),f
 count=0;maximum=0.
 for field in a:
  x=a[field].str.replace(' 00:00:00','',regex=False);y=b[field].str.replace(' 00:00:00','',regex=False)
  if field in ('supported','candidate','stable'):
   x=x.map({'True':'1','False':'0'});assert (x==y).all(),(f,field)
  elif field in ('rate_C','rate_TC','rate_gap'):
   for u,v in zip(x,y):
    if not u:assert not v
    else:maximum=max(maximum,abs(float(u)-float(v)));assert abs(float(u)-float(v))<=1e-12
  else:assert (x==y).all(),(f,field,pd.concat([x,y],axis=1).loc[x.ne(y)].head())
  count+=len(a)
 checks.append(dict(file=f,rows=len(a),comparisons=count,max_abs=maximum));print('PASS',f,len(a),count,maximum,flush=True)
pd.DataFrame(checks).to_csv(HERE/'structural_comparison.csv',index=False)
print('STRUCTURAL_PASS',sum(r['comparisons'] for r in checks),flush=True)

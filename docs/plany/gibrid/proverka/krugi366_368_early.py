"""Independent training-only direct/capped/shared-tail conditional means."""
from pathlib import Path
import importlib.util
import json
import hashlib
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked360early',Path(__file__).with_name('krugi360_362_early.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
ROOT=old.ROOT;CHOICE=ROOT/'early_366/CHOICE.json';CARD=ROOT/'kartochki/K369_371_krugi366_368.md'
RULES=('P5','P22','P63')


def training_split(frame,year):
 train,valid=old.early.split(frame,year)
 exception=train.ticker.eq('IRAO')&train.tp.eq(pd.Timestamp('2015-01-20'))
 assert int(exception.sum())==1
 return train.loc[~exception].copy(),valid


def average(frame,prior,strength):
 return (frame[['Z','R','I']].sum().to_numpy()+strength*np.asarray(prior))/(len(frame)+strength)


def train(frame,n):
 p=frame.copy();p['R']=p.y/p.B;p['Z']=np.minimum(p.R,8.);p['I']=p.R.gt(8.).astype(float)
 E=np.maximum(p.R-8.,0.);positive=E>0;L=float(E[positive].mean()) if positive.any() else 0.
 prior=p[['Z','R','I']].mean().to_numpy();groups={g:average(p.loc[p.g.eq(g)],prior,17.) for g in range(3 if n==366 else 4)}
 rows=[]
 for ticker,block in p.groupby('ticker',sort=True):
  base=average(block,prior,22.)
  for g in range(-1,3 if n==366 else 4):
   conditional=base if g==-1 else average(block.loc[block.g.eq(g)],groups[g],22.)
   rows.append(dict(ticker=ticker,g=g,Z0=float(base[0]),R0=float(base[1]),I0=float(base[2]),Z1=float(conditional[0]),R1=float(conditional[1]),I1=float(conditional[2])))
 return dict(table=rows,prior=prior.tolist(),groups={str(k):v.tolist() for k,v in groups.items()},L=L,exceedances=int(positive.sum()))


def lookup(query,model):
 table=pd.DataFrame(model['table']).set_index(['ticker','g'])
 out=table.reindex(pd.MultiIndex.from_frame(query[['ticker','g']])).reset_index()
 assert np.isfinite(out[['Z0','R0','I0','Z1','R1','I1']]).all().all()
 return out


def totals(query,model,rule):
 p=lookup(query,model)
 if rule=='P5':T0,T1=p.Z0.to_numpy(),p.Z1.to_numpy()
 elif rule=='P22':T0,T1=p.R0.to_numpy(),p.R1.to_numpy()
 elif rule=='P63':T0,T1=(p.Z0+p.I0*model['L']).to_numpy(),(p.Z1+p.I1*model['L']).to_numpy()
 else:raise ValueError(rule)
 assert (T0>0).all() and (T1>0).all()
 return T0,T1,p.Z0.to_numpy(),p.Z1.to_numpy()


def signal(query,model,rule,active):
 T0,T1,Z0,Z1=totals(query,model,rule)
 x=np.column_stack([np.log(Z1/Z0),np.log(T1/Z1),-np.log(T0/Z0)])
 same=T1==T0;x[same,2]=-(x[same,0]+x[same,1])
 np.testing.assert_allclose(x.sum(axis=1),np.log(T1/T0),rtol=1e-12,atol=1e-14)
 if not active:x[:]=0.
 return x


def compute():
 records=[]
 for period,year in [('full',2016),('T2019',2018)]:
  for h in (1,5,22):
   for n in (366,367,368):
    p=old.panel(f'{year}-12-31',h,n-6);tr,va=training_split(p,year);model=train(tr,n);rules={}
    for rule in RULES:
     T0,T1,_,_=totals(va,model,rule)
     base=old.early.m17(va,va.B.to_numpy()*T0);conditional=old.early.m17(va,va.B.to_numpy()*T1)
     rules[rule]=dict(base=base,conditional=conditional,active=conditional<base)
    row=dict(period=period,h=h,round=n,ntrain=len(tr),nval=len(va),last_train=str(tr.tp.max().date()),first_val=str(va.date.min().date()),excluded=1,model=model,rules=rules)
    records.append(row);print('EARLY366',period,h,n,'tail',model['exceedances'],model['L'],rules,flush=True)
 Path(__file__).with_name('CHOICE_366_INDEPENDENT.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
 return records

def compare(records):
 stored=json.loads(CHOICE.read_text());maximum=0.;table_delta=0.;count=0;rule_rows=[]
 for r in records:
  item=stored[r['period']][str(r['h'])][str(r['round'])]
  for col in ('ntrain','nval','last_train','first_val'):assert item[col]==r[col]
  assert item['high']==r['model']['exceedances']
  np.testing.assert_allclose(item['excess'],r['model']['L'],rtol=1e-12,atol=1e-14)
  for rule in RULES:
   own=r['rules'][rule];saved=item[rule];assert saved['active']==own['active']
   np.testing.assert_allclose([own['base'],own['conditional']],[saved['base'],saved['conditional']],rtol=2e-12,atol=2e-13)
   maximum=max(maximum,abs(own['base']-saved['base']),abs(own['conditional']-saved['conditional']))
   rule_rows.append(dict(period=r['period'],h=r['h'],round=r['round'],rule=rule,**own))
  for row in r['model']['table']:
   own=np.array([row['Z1'],row['R1'],row['I1']]);saved=np.asarray(item['table'][row['ticker']][str(row['g'])])
   np.testing.assert_allclose(own,saved,rtol=1e-12,atol=1e-14);table_delta=max(table_delta,float(abs(own-saved).max()));count+=3
 pd.DataFrame(rule_rows).to_csv(Path(__file__).with_name('CHOICE_366_FLAGS.csv'),index=False)
 result=dict(status='PASS',decisions=54,table_scalars=count,max_validation_difference=maximum,max_table_difference=table_delta,
             choice_sha256=hashlib.sha256(CHOICE.read_bytes()).hexdigest(),card_sha256=hashlib.sha256(CARD.read_bytes()).hexdigest(),no_evaluation_opened=True,
             excluded_train_IRAO_per_model=1,validation_years=[2016,2018])
 Path(__file__).with_name('EARLY_366_368_CHECK.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(result,ensure_ascii=False),flush=True)
 return stored

if __name__=='__main__':compare(compute())

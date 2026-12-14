"""Independent R6 Decimal110 replay, original-mass support and sign criteria."""
from pathlib import Path
from decimal import Decimal,localcontext
import json,sys
import numpy as np
import pandas as pd
from independent import predict,RULES,QCOL,PRECISION,r3
from admission import inputs
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5];DOC=ROOT/'docs/plany/gibrid';PAIRS=['C_S','B0_BS','BI_BA','C_I','B0_BI','BS_BA','BA_H','S_H','I_H','C_H'];GROUP={'S':PAIRS[:3],'I':PAIRS[3:6],'H':PAIRS[6:9]};ZERO=Decimal('1e-55')
def sg(x):return 0 if abs(x)<=ZERO else int(x>0)-int(x<0)
def loss(y,f):
 z=Decimal.from_float(float(y))/f;return z-1-z.ln()
def data_fields(p):
 out={c:[loss(y,v) for y,v in zip(p.rv,p[c])] for c in RULES+['raw_'+c for c in RULES]}
 for c in RULES:out['clip_'+c]=[x-y for x,y in zip(out['raw_'+c],out[c])]
 for prefix in ['','raw_','clip_']:
  for pair in PAIRS:
   a,b=pair.split('_');out[prefix+pair]=[x-y for x,y in zip(out[prefix+a],out[prefix+b])]
  out[prefix+'J']=[x-y for x,y in zip(out[prefix+'I_H'],out[prefix+'C_S'])]
 for i in range(len(p)):
  for prefix in ['','raw_','clip_']:
   v=lambda c:out[prefix+c][i]
   assert abs(v('C_S')+v('S_H')-v('C_H'))<Decimal('1e-80');assert abs(v('C_I')+v('I_H')-v('C_H'))<Decimal('1e-80');assert abs(v('J')-(v('S_H')-v('C_I')))<Decimal('1e-80')
  for pair in PAIRS+['J']:assert abs(out['raw_'+pair][i]-out[pair][i]-out['clip_'+pair][i])<Decimal('1e-80')
 return out

def aggregate(p):
 summary=[];names=[];support=[]
 with localcontext() as ctx:
  ctx.prec=PRECISION;values=data_fields(p)
  for period in ['all',2,3,4]:
   ix=p.index if period=='all' else p.index[p.quarter.eq(period)];block=p.loc[ix];counts=block.groupby('ticker').size().to_dict();weights={i:Decimal(1)/(17*counts[p.loc[i,'ticker']]) for i in ix}
   def avg(indices):return {c:sum((weights[i]*v[i] for i in indices),Decimal(0)) for c,v in values.items()}
   totals=avg(ix);summary.append(dict(period=str(period),n=len(ix),**totals));parts=[]
   for group in ['empty','filled','rectangle']:
    mask=block.n_is.eq(0) if group=='empty' else (block.n_is.gt(0)&~block.rectangle if group=='filled' else block.rectangle);selected=block.index[mask];fields=avg(selected);mass=sum((weights[i] for i in selected),Decimal(0));support.append(dict(period=str(period),group=group,n=len(selected),mass=mass,**fields));parts.append(fields)
   for c in totals:assert abs(sum((r[c] for r in parts),Decimal(0))-totals[c])<Decimal('1e-80')
   for ticker,g in block.groupby('ticker'):names.append(dict(period=str(period),ticker=ticker,n=len(g),**{c:sum((v[i] for i in g.index),Decimal(0))/len(g) for c,v in values.items()}))
 print('IDENTITIES PASS all rows, scales, groups and original-mass additivity',flush=True);return pd.DataFrame(summary),pd.DataFrame(names),pd.DataFrame(support)

def criteria(s,n,u):
 tests=[];hyp=[]
 for group,pairs in GROUP.items():
  passed=True
  for pair in pairs:
   gain=s.loc[s.period.eq('all'),pair].iloc[0];quarters=sum(sg(x)>0 for x in s.loc[~s.period.eq('all'),pair]);positive=sum(sg(x)>0 for x in n.loc[n.period.eq('all'),pair]);good=sg(gain)>0 and quarters>=2 and positive>=9;tests.append(dict(group=group,pair=pair,gain=gain,positive_quarters=quarters,positive_names=positive,passed=good));passed &= good
  row=dict(group=group,passed=passed)
  if group=='H':
   filled=sum(u.loc[u.period.eq('all')&u.group.isin(['filled','rectangle']),'BA_H'],Decimal(0));rectangle=u.loc[u.period.eq('all')&u.group.eq('rectangle'),'BA_H'].iloc[0];quarters=sum(sg(x)>0 for x in u.loc[~u.period.eq('all')&u.group.eq('rectangle'),'BA_H']);row.update(filled_gain=filled,rectangle_gain=rectangle,rectangle_quarters=quarters,passed=passed and sg(filled)>0 and sg(rectangle)>0 and quarters>=2)
  hyp.append(row)
 return pd.DataFrame(tests),pd.DataFrame(hyp)

def own():
 permit=json.loads((HERE/'ADMISSION.json').read_text());assert permit['status']=='PASS_VAL2018_OFFLINE';raw,cal,manifest=inputs();allq,facts=r3.join_quotes(raw);history=allq.merge(facts[['ticker','date','tp','rv']],on=['ticker','date'],validate='one_to_one');query=allq.loc[allq.date.dt.quarter.ge(2),QCOL].reset_index(drop=True);p,cells,checks=predict(query,history,permit['tickers'],True);print('BUILT',len(p),'rows; Newton',checks,flush=True)
 for quarter,tau in [(2,'2018-04-01'),(3,'2018-07-01'),(4,'2018-10-01')]:
  q=query.loc[query.date.dt.quarter.eq(quarter)].reset_index(drop=True);baseline=p.loc[p.quarter.eq(quarter)].reset_index(drop=True);cut=history.loc[history.date.lt(tau)&history.tp.lt(tau)];pd.testing.assert_frame_equal(baseline,predict(q,cut,permit['tickers']),check_exact=True);changed=history.copy();changed.loc[~(changed.date.lt(tau)&changed.tp.lt(tau)),'rv']=99999.;pd.testing.assert_frame_equal(baseline,predict(q,changed,permit['tickers']),check_exact=True);first=q.date.eq(q.date.min());pd.testing.assert_frame_equal(baseline.loc[first].reset_index(drop=True),predict(q.loc[first].reset_index(drop=True),cut,permit['tickers']),check_exact=True);print('PREFIX PASS',quarter,len(cut),len(q),flush=True)
 p=p.merge(facts,on=['ticker','date'],validate='one_to_one');p['weight']=1/(17*p.groupby('ticker').ticker.transform('size'));p['quarter_weight']=1/(17*p.groupby(['quarter','ticker']).ticker.transform('size'));old=pd.read_parquet(HERE.parent/'r5/INDEPENDENT.parquet',columns=['ticker','date','A_C','A_M']);m=p.merge(old,on=['ticker','date'],validate='one_to_one');repeat=0.
 for a,b in [('C','A_C'),('H','A_M')]:
  x=np.array([float(v) for v in m[a]]);np.testing.assert_allclose(x,m[b],rtol=1e-12,atol=0);repeat=max(repeat,float(np.max(np.abs(x/m[b]-1))))
 print('R5 REPEATS PASS max_relative',repeat,flush=True);p.to_csv(HERE/'INDEPENDENT.csv',index=False);numeric=p.copy()
 for c in RULES+['raw_'+r for r in RULES]+['a','lower','upper']:numeric[c]=[float(v) for v in numeric[c]]
 numeric.to_parquet(HERE/'INDEPENDENT.parquet',index=False);cells.to_csv(HERE/'CELLS.csv',index=False);(HERE/'NEWTON.json').write_text(json.dumps(checks,indent=2)+'\n');s,n,u=aggregate(p)
 for filename,frame in [('SUMMARY',s),('BY_NAME',n),('SUPPORT',u)]:frame.to_csv(HERE/f'{filename}.csv',index=False)
 with localcontext() as ctx:ctx.prec=PRECISION;tests,hyp=criteria(s,n,u)
 tests.to_csv(HERE/'TESTS.csv',index=False);hyp.to_csv(HERE/'HYPOTHESES.csv',index=False);return p,cells,s,n,u

def read_decimal(path,text,integers):
 x=pd.read_csv(path,dtype=str,keep_default_na=False)
 for c in x:
  if c in text:continue
  if c in integers:
   def parse(v):
    if not v:return None
    value=Decimal(v);assert value==value.to_integral_value();return int(value)
   x[c]=x[c].map(parse)
  elif c in ['rectangle','passed']:x[c]=x[c].map({'True':True,'False':False})
  else:x[c]=x[c].map(lambda v:Decimal(v) if v else None)
 return x

def compare(p,cells,s,n,u):
 target=DOC/'g006/reserve/r6';a=pd.read_parquet(ROOT/'data/regen/gl3v_gibrid/g006/r6/h22.parquet');keys=['ticker','date'];a=a.sort_values(keys).reset_index(drop=True);p=p.sort_values(keys).reset_index(drop=True);pd.testing.assert_frame_equal(a[keys+['tp','rv']],p[keys+['tp','rv']],check_exact=True);exact=['quarter','s','n_is','rectangle','F','G'];relative=RULES+['raw_'+c for c in RULES]+['lower','upper'];absolute=['a','weight','quarter_weight'];maxrel=maxabs=0.
 for c in exact:np.testing.assert_array_equal(a[c],p[c])
 for c in relative:
  values=np.array([float(v) for v in p[c]]);np.testing.assert_allclose(a[c],values,rtol=1e-12,atol=0,err_msg=c);maxrel=max(maxrel,float(np.max(np.abs(a[c]/values-1))))
 for c in absolute:
  values=np.array([float(v) for v in p[c]]);np.testing.assert_allclose(a[c],values,rtol=0,atol=1e-10,err_msg=c);maxabs=max(maxabs,float(np.max(np.abs(a[c]-values))))
 print('FORECASTS PASS exact',len(exact),'relative',len(relative),'absolute',len(absolute),'max_relative',maxrel,'max_absolute',maxabs,flush=True)
 comparisons=0;maximum=Decimal(0)
 with localcontext() as ctx:
  ctx.prec=PRECISION
  for file,own,key,text,ints in [('cells.csv',cells,['quarter','ticker','s'],['ticker'],['quarter','s','n_is','w']),('summary.csv',s,['period'],['period'],['n']),('names.csv',n,['period','ticker'],['period','ticker'],['n']),('support.csv',u,['period','group'],['period','group'],['n'])]:
   b=read_decimal(target/file,text,ints).set_index(key).loc[pd.MultiIndex.from_frame(own[key]) if len(key)>1 else own[key[0]]].reset_index();assert set(own.columns).issubset(b.columns)
   for c in own:
    if c in text:continue
    for x,y in zip(own[c],b[c]):
     if c in ints or c=='rectangle':assert x==y
     else:assert abs(x-y)<=Decimal('1e-10'),(file,c,x,y);maximum=max(maximum,abs(x-y));assert sg(x)==sg(y),(file,c,'sign')
     comparisons+=1
  tests,hyp=criteria(s,n,u);b=read_decimal(target/'tests.csv',['group','pair'],['positive_quarters','positive_names'])
  for row in tests.itertuples():
   r=b.loc[b.pair.eq(row.pair)].iloc[0];assert abs(r.gain-row.gain)<Decimal('1e-10') and r.positive_quarters==row.positive_quarters and r.positive_names==row.positive_names and r.passed==row.passed
  registry=read_decimal(target/'registry.csv',['period','kind','rule'],['h']);assert len(registry)==16
  for row in registry.itertuples():assert abs(row.score-s.loc[s.period.eq('all'),row.rule].iloc[0])<Decimal('1e-10')
  b=read_decimal(target/'hypotheses.csv',['group'],['rectangle_quarters'])
  for row in hyp.itertuples():
   r=b.loc[b.group.eq(row.group)].iloc[0];assert r.passed==row.passed
   if row.group=='H':assert abs(r.filled_gain-row.filled_gain)<Decimal('1e-10') and abs(r.rectangle_gain-row.rectangle_gain)<Decimal('1e-10') and r.rectangle_quarters==row.rectangle_quarters
 print('DECIMAL TABLES PASS cells/summary/names/support numeric_cells',comparisons,'max_absolute',maximum,'strict_sign_band',ZERO,flush=True);print(tests.to_string(index=False),flush=True);print(hyp.to_string(index=False),flush=True)
def load_own():
 p=read_decimal(HERE/'INDEPENDENT.csv',['ticker','date','tp'],['quarter','s','n_is']);p.date=pd.to_datetime(p.date);p.tp=pd.to_datetime(p.tp)
 for c in ['F','G','rv','weight','quarter_weight']:p[c]=p[c].map(float)
 return p,read_decimal(HERE/'CELLS.csv',['ticker'],['quarter','s','n_is','w']),read_decimal(HERE/'SUMMARY.csv',['period'],['n']),read_decimal(HERE/'BY_NAME.csv',['period','ticker'],['n']),read_decimal(HERE/'SUPPORT.csv',['period','group'],['n'])
if __name__=='__main__':
 p,cells,s,n,u=load_own() if '--compare-only' in sys.argv else own()
 if '--independent-only' not in sys.argv:compare(p,cells,s,n,u)

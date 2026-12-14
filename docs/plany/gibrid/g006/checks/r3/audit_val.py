"""Independent exact-R3 replay and literal QLIKE aggregation, val2018 only."""
from pathlib import Path
import sys,json,math,hashlib
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5];DOC=ROOT/'docs/plany/gibrid'
sys.path.insert(0,str(HERE));from admission import inputs
from independent import predict,join_quotes,NAMES
FORECASTS=['F','G','D0','m0','m1','P00','P01','P10','P11','W0','W1']
FLAGS=['upper','lower','either','change0','change1']
PAIRS=[('D0','P00'),('F','P00'),('G','P00'),('P00','P10'),('W0','P10'),('P00','P01'),('P01','P11'),('W1','P11'),('P10','P11'),('m0','m1')]
def loss(y,f):
 r=float(y)/float(f);return r-math.log(r)-1

def aggregate(p):
 result=[]
 for period in ['all',2,3,4]:
  g=p if period=='all' else p.loc[p.quarter.eq(period)]
  count=g.groupby('ticker').size().to_dict();weights=[1/(17*count[t]) for t in g.ticker];assert abs(math.fsum(weights)-1)<1e-14
  def avg(values):return math.fsum(w*float(v) for w,v in zip(weights,values))
  r=dict(period=str(period),n=len(g));scores={}
  for f in FORECASTS:scores[f]=[loss(y,x) for y,x in zip(g.rv,g[f])];r[f]=avg(scores[f])
  for j,cols in [(0,['F','G']),(1,NAMES)]:
   low=g[cols].min(axis=1);high=g[cols].max(axis=1)
   # Diagnostic loss only; never export rowwise oracle predictions.
   vals=[0. if l<=y<=h else loss(y,l if y<l else h) for y,l,h in zip(g.rv,low,high)];r[f'H{j}']=avg(vals)
  for flag in FLAGS:r[flag]=avg(g[flag])
  for a,b in PAIRS:r[f'{a}_{b}']=avg([x-y for x,y in zip(scores[a],scores[b])])
  r['interaction']=r['P01_P11']-r['P00_P10'];assert abs(r['interaction']-(r['P10_P11']-r['P00_P01']))<1e-14;result.append(r)
 return pd.DataFrame(result)

def criteria(s):
 out=[]
 for name,pairs in [('A',['D0_P00','F_P00','G_P00']),('B',['P00_P10','W0_P10']),('D',['P00_P01'])]:
  passed=True
  for pair in pairs:
   total=float(s.loc[s.period.eq('all'),pair].iloc[0]);positive=int(s.loc[~s.period.eq('all'),pair].gt(0).sum());passed &= total>0 and positive>=2;out.append(dict(criterion=name,contrast=pair,gain=total,positive_quarters=positive,passed_component=total>0 and positive>=2))
  for row in out:
   if row['criterion']==name:row['passed']=bool(passed)
 return pd.DataFrame(out)

def independent():
 assert json.loads((HERE/'ADMISSION.json').read_text())['status']=='PASS_VAL2018_OFFLINE';raw,cal,manifest=inputs();query,facts=join_quotes(raw);history=query.merge(facts[['ticker','date','tp','rv']],on=['ticker','date'],validate='one_to_one');query=query.loc[query.date.dt.quarter.ge(2)].reset_index(drop=True);p=predict(query,history)
 # Physical removal and arbitrary replacement of unavailable targets by each quarter.
 for q,tau in [(2,'2018-04-01'),(3,'2018-07-01'),(4,'2018-10-01')]:
  queryq=query.loc[query.date.dt.quarter.eq(q)].reset_index(drop=True);baseline=predict(queryq,history);cut=history.loc[history.date.lt(tau)&history.tp.lt(tau)].reset_index(drop=True);pd.testing.assert_frame_equal(baseline,predict(queryq,cut),check_exact=True);changed=history.copy();changed.loc[~(changed.date.lt(tau)&changed.tp.lt(tau)),'rv']=99999.;pd.testing.assert_frame_equal(baseline,predict(queryq,changed),check_exact=True)
 p=p.merge(facts,on=['ticker','date'],validate='one_to_one');p['weight']=1/(17*p.groupby('ticker').ticker.transform('size'));p['quarter_weight']=1/(17*p.groupby(['quarter','ticker']).ticker.transform('size'))
 old=pd.read_parquet(ROOT/'data/regen/gl3v_gibrid/g006/r2/h22.parquet',columns=['ticker','date','ua','wa']);z=p.merge(old,on=['ticker','date'],validate='one_to_one');np.testing.assert_array_equal(z.u,z.ua);np.testing.assert_array_equal(z.D0,z.wa)
 # Save only registered rule forecasts, never oracle projections.
 p.to_parquet(HERE/'INDEPENDENT.parquet',index=False);s=aggregate(p);s.to_csv(HERE/'SUMMARY.csv',index=False);criteria(s).to_csv(HERE/'CRITERIA.csv',index=False);print('INDEPENDENT PASS rows',len(p),'D0 matches R2A exactly; 3 physical prefix/mutation checks')
 return p,s

def compare(p,s):
 path=ROOT/'data/regen/gl3v_gibrid/g006/r3/h22.parquet';a=pd.read_parquet(path);assert len(a)==len(p);keys=['ticker','date'];a=a.sort_values(keys).reset_index(drop=True);p=p.sort_values(keys).reset_index(drop=True);pd.testing.assert_frame_equal(a[keys+['tp','rv']],p[keys+['tp','rv']],check_exact=True)
 exact=['quarter','s','a','N0','n0','N1','n1','u']+FLAGS;numeric=['m0','m1','mstar','P00','P01','P10','P11','W0','W1','weight','quarter_weight'];maxrel=0.
 for col in exact:np.testing.assert_array_equal(a[col],p[col],err_msg=col)
 for col in numeric:
  np.testing.assert_allclose(a[col],p[col],rtol=1e-12,atol=0,err_msg=col);maxrel=max(maxrel,float(np.max(np.abs((a[col]-p[col])/p[col]))))
 for col in NAMES+['D0']:np.testing.assert_array_equal(a[col],p[col],err_msg=col)
 target=DOC/'g006/reserve/r3';b=pd.read_csv(target/'summary.csv',dtype={'period':str});assert set(b.period)==set(s.period);b=b.set_index('period').loc[s.period].reset_index();assert set(s.columns).issubset(b.columns);maxabs=0
 for c in s.columns:
  if c=='period':continue
  diff=float(np.max(np.abs(b[c]-s[c])));maxabs=max(maxabs,diff);np.testing.assert_allclose(b[c],s[c],rtol=0,atol=1e-10,err_msg=c)
 print('AUTHOR PASS exact columns',len(exact)+len(NAMES)+1,'numeric columns',len(numeric),'max_relative',maxrel,'aggregate_cells',4*(len(s.columns)-1),'max_absolute',maxabs)
 tests=pd.read_csv(target/'tests.csv');assert len(tests)==10
 for a0,b0 in PAIRS:
  pair=a0+'_'+b0;row=tests.loc[tests.pair.eq(pair)].iloc[0];total=float(s.loc[s.period.eq('all'),pair].iloc[0]);nq=int(s.loc[~s.period.eq('all'),pair].gt(0).sum());assert abs(row.gain-total)<=1e-10 and row.positive_quarters==nq and bool(row.passed)==(total>0 and nq>=2)
 registry=pd.read_csv(target/'registry.csv');assert len(registry)==13
 for row in registry.itertuples():assert abs(row.score-float(s.loc[s.period.eq('all'),row.rule].iloc[0]))<=1e-10
 print('TESTS PASS 10 contrasts; REGISTRY PASS 13 scores')
 print('OUTPUT SHA256',hashlib.sha256(path.read_bytes()).hexdigest());print(criteria(s).to_string(index=False))
if __name__=='__main__':
 if '--compare-only' in sys.argv:p=pd.read_parquet(HERE/'INDEPENDENT.parquet');s=pd.read_csv(HERE/'SUMMARY.csv',dtype={'period':str})
 else:p,s=independent()
 if '--independent-only' not in sys.argv:compare(p,s)

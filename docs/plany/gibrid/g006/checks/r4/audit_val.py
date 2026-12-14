"""Independent R4 val2018 replay, plain QLIKE, registered contrasts and identities."""
from pathlib import Path
import sys,json,math,hashlib
import numpy as np
import pandas as pd
from independent import predict,r3,NAMES,RULES
from admission import inputs
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5];DOC=ROOT/'docs/plany/gibrid'
PAIRS=['B_D','U_D','B_T','M0_T','W_E','T_S','R_E','B_U','B_E','B_M0','T_W','S_E','T_E','M0_E'];GROUPS={'A':['B_D','U_D'],'B':['B_T','M0_T'],'C':['W_E','T_S','R_E']}
def loss(y,p):
 r=float(y)/float(p);return r-math.log(r)-1

def aggregate(p):
 result=[];postmax=0.
 for period in ['all',2,3,4]:
  g=p if period=='all' else p.loc[p.quarter.eq(period)];n=g.groupby('ticker').size().to_dict();weights=[1/(17*n[t]) for t in g.ticker];assert abs(math.fsum(weights)-1)<1e-14
  def avg(values):return math.fsum(w*float(x) for w,x in zip(weights,values))
  score={rule:[loss(y,v) for y,v in zip(g.rv,g[rule])] for rule in RULES};row=dict(period=str(period),n=len(g));row.update({rule:avg(score[rule]) for rule in RULES});row.update({c:avg(g[c]) for c in ['below','above','inside']});assert abs(row['below']+row['above']+row['inside']-1)<1e-14
  for pair in PAIRS:
   a,b=pair.split('_');row[pair]=avg([x-y for x,y in zip(score[a],score[b])])
  post=[(b-e)-((b-d)+(b-u)) for b,e,d,u in zip(score['B'],score['E'],score['D'],score['U'])];postmax=max(postmax,max(abs(x) for x in post));assert max(abs(x) for x in post)<1e-10
  assert abs(row['B_E']-row['B_D']-row['B_U'])<1e-10;row['J']=row['W_E']-row['T_S'];assert abs(row['J']-(row['S_E']-row['T_W']))<1e-10;result.append(row)
 print('IDENTITIES PASS postrow_max',postmax,flush=True);return pd.DataFrame(result)

def criteria(s):
 rows=[]
 for group,pairs in GROUPS.items():
  component=[]
  for pair in pairs:
   gain=float(s.loc[s.period.eq('all'),pair].iloc[0]);n=int(s.loc[~s.period.eq('all'),pair].gt(0).sum());component.append(dict(group=group,pair=pair,gain=gain,positive_quarters=n,passed_component=gain>0 and n>=2))
  passed=all(row['passed_component'] for row in component)
  for row in component:row['passed']=passed;rows.append(row)
 return pd.DataFrame(rows)

def independent():
 assert json.loads((HERE/'ADMISSION.json').read_text())['status']=='PASS_VAL2018_OFFLINE';raw,cal,manifest=inputs();query,facts=r3.join_quotes(raw);history=query.merge(facts[['ticker','date','tp','rv']],on=['ticker','date'],validate='one_to_one');query=query.loc[query.date.dt.quarter.ge(2)].reset_index(drop=True);p=predict(query,history);print('PREDICTIONS BUILT',len(p),flush=True)
 # Registered tests on frozen origin requests; facts are not passed to prediction.
 for quarter,tau in [(2,'2018-04-01'),(3,'2018-07-01'),(4,'2018-10-01')]:
  q=query.loc[query.date.dt.quarter.eq(quarter)].reset_index(drop=True);baseline=p.loc[p.quarter.eq(quarter)].reset_index(drop=True);cut=history.loc[history.date.lt(tau)&history.tp.lt(tau)].reset_index(drop=True);pd.testing.assert_frame_equal(baseline,predict(q,cut),check_exact=True);changed=history.copy();changed.loc[~(changed.date.lt(tau)&changed.tp.lt(tau)),'rv']=99999.;pd.testing.assert_frame_equal(baseline,predict(q,changed),check_exact=True)
  first=q.date.eq(q.date.min());pd.testing.assert_frame_equal(baseline.loc[first].reset_index(drop=True),predict(q.loc[first].reset_index(drop=True),cut),check_exact=True);print('PREFIX PASS',quarter,len(cut),len(q),flush=True)
 p=p.merge(facts,on=['ticker','date'],validate='one_to_one');p['weight']=1/(17*p.groupby('ticker').ticker.transform('size'));p['quarter_weight']=1/(17*p.groupby(['quarter','ticker']).ticker.transform('size'))
 old=pd.read_parquet(HERE.parent/'r3/INDEPENDENT.parquet',columns=['ticker','date','m0','P00','P01']);merged=p.merge(old,on=['ticker','date'],validate='one_to_one')
 for a,b in [('M0','m0'),('B','P00'),('E','P01')]:np.testing.assert_array_equal(merged[a],merged[b])
 for condition,a,b in [(p.below,'E','D'),(p.below,'U','B'),(p.above,'E','U'),(p.above,'D','B'),(p.inside,'B','E'),(p.inside,'B','D'),(p.inside,'B','U')]:np.testing.assert_array_equal(p.loc[condition,a],p.loc[condition,b])
 p.to_parquet(HERE/'INDEPENDENT.parquet',index=False);s=aggregate(p);s.to_csv(HERE/'SUMMARY.csv',index=False);criteria(s).to_csv(HERE/'CRITERIA.csv',index=False);print('R3 EXACT REPEATS PASS M0/B/E',flush=True);return p,s

def compare(p,s):
 path=ROOT/'data/regen/gl3v_gibrid/g006/r4/h22.parquet';a=pd.read_parquet(path);keys=['ticker','date'];a=a.sort_values(keys).reset_index(drop=True);p=p.sort_values(keys).reset_index(drop=True);assert len(a)==len(p);pd.testing.assert_frame_equal(a[keys+['tp','rv']],p[keys+['tp','rv']],check_exact=True)
 exact=['quarter','s','N','n','Ni','down','up','below','above','inside']+NAMES+['L0','U0','L1','U1'];relative=RULES;absolute=['d','u','dbar','ubar','v0','v1','a0','a1','weight','quarter_weight'];maxrel=maxabs=0.
 for col in exact:np.testing.assert_array_equal(a[col],p[col],err_msg=col)
 for col in relative:np.testing.assert_allclose(a[col],p[col],rtol=1e-12,atol=0,err_msg=col);maxrel=max(maxrel,float(np.max(np.abs((a[col]-p[col])/p[col]))))
 for col in absolute:np.testing.assert_allclose(a[col],p[col],rtol=0,atol=1e-10,err_msg=col);maxabs=max(maxabs,float(np.max(np.abs(a[col]-p[col]))))
 for c1,c2 in [('d','u'),('v0','v1')]:
  for c in (c1,c2):np.testing.assert_array_equal(a[c].eq(0),p[c].eq(0))
 target=DOC/'g006/reserve/r4';b=pd.read_csv(target/'summary.csv',dtype={'period':str});b=b.set_index('period').loc[s.period].reset_index();aggmax=0.
 for c in s.columns:
  if c=='period':continue
  np.testing.assert_allclose(b[c],s[c],rtol=0,atol=1e-10,err_msg=c);aggmax=max(aggmax,float(np.max(np.abs(b[c]-s[c]))))
 tests=pd.read_csv(target/'tests.csv');assert len(tests)==14
 for pair in PAIRS:
  row=tests.loc[tests.pair.eq(pair)].iloc[0];gain=float(s.loc[s.period.eq('all'),pair].iloc[0]);nq=int(s.loc[~s.period.eq('all'),pair].gt(0).sum());assert abs(row.gain-gain)<=1e-10 and row.positive_quarters==nq and bool(row.passed)==(gain>0 and nq>=2)
 registry=pd.read_csv(target/'registry.csv');assert len(registry)==9
 for row in registry.itertuples():assert abs(row.score-float(s.loc[s.period.eq('all'),row.rule].iloc[0]))<=1e-10
 print('TESTS PASS 14 contrasts; REGISTRY PASS 9 scores',flush=True)
 print('AGGREGATE IDENTITIES PASS first_max',float(np.max(np.abs(s.B_E-s.B_D-s.B_U))),'second_max',float(np.max(np.abs(s.J-(s.S_E-s.T_W)))),flush=True)
 print('AUTHOR PASS exact columns',len(exact),'forecast columns',len(relative),'absolute columns',len(absolute),'max_relative',maxrel,'max_absolute_fields',maxabs,'aggregate_cells',4*(len(s.columns)-1),'aggregate_max_absolute',aggmax,flush=True)
 print(criteria(s).to_string(index=False),flush=True);print('OUTPUT SHA256',hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
 if '--compare-only' in sys.argv:p=pd.read_parquet(HERE/'INDEPENDENT.parquet');s=pd.read_csv(HERE/'SUMMARY.csv',dtype={'period':str})
 else:p,s=independent()
 if '--independent-only' not in sys.argv:compare(p,s)

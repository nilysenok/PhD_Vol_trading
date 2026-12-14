"""Independent saved-only T005/DSR/entry-mass arithmetic, no project imports."""
import hashlib,json,math,statistics
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend');CEL=ROOT/'docs/plany/trend/cel';BASE=Path('/tmp/ROUND50_A2_ACTUAL');OUT=Path(__file__).parent
sources=[CEL/'reestr.csv',CEL/'vorota.csv',BASE/'RESULT.json',BASE/'S3.parquet',BASE/'S4.parquet',Path('/tmp/ROUND50_PRODUCER_ACTUAL/RESULT.json'),ROOT/'docs/plany/trend/a_itog/stavka_dissertacii.csv']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
before={str(p):sha(p) for p in sources}
main=json.loads((BASE/'RESULT.json').read_text());train=json.loads(Path('/tmp/ROUND50_PRODUCER_ACTUAL/RESULT.json').read_text());candidate=main['candidate']
reg=pd.read_csv(CEL/'reestr.csv');gate=pd.read_csv(CEL/'vorota.csv');assert list(gate.num)==list(range(1,len(gate)+1)) and len(gate) in (130,131)
dev=dict(zip(reg.name,reg.sharpe));dev[candidate]=next(r['metrics']['sharpe'] for r in train['rows'] if r['name']==candidate)
if len(gate)==130:
 gate=pd.concat([gate,pd.DataFrame([{'num':131,'s3':gate.iloc[-1].s3,'s4':candidate,'S3_sharpe':main['periods']['main']['S3']['sharpe'],'S4_sharpe':main['periods']['main']['S4']['sharpe']}])],ignore_index=True);overlay=True
else:overlay=False
sg=lambda x:int(x>0)-int(x<0)
seen=set();counts={s:[0,0] for s in ('S3','S4')};missing=[];both=[0,0]
for r in gate.to_dict('records'):
 valid={}
 for s in ('S3','S4'):
  n=r[s.lower()]
  if n not in dev:
   assert n.endswith('+exd'),n;missing.append(n);valid[s]=None;continue
  ok=sg(float(dev[n]))==sg(float(r[s+'_sharpe']));valid[s]=ok
  if n not in seen:seen.add(n);counts[s][0]+=int(ok);counts[s][1]+=1
 if all(valid[s] is not None for s in ('S3','S4')):both[0]+=int(all(valid.values()));both[1]+=1
counts['вместе']=[sum(counts[s][i] for s in ('S3','S4')) for i in (0,1)];counts['пары (обе)']=both
rate=pd.read_csv(ROOT/'docs/plany/trend/a_itog/stavka_dissertacii.csv');rate=pd.Series(rate.stavka_annual.values,index=pd.to_datetime(rate.date));result={};net_series={}
for s in ('S3','S4'):
 q=pd.read_parquet(BASE/(s+'.parquet'),filters=[('date','>=',pd.Timestamp('2022-01-03')),('date','<=',pd.Timestamp('2026-02-03'))]);q=q[(q.date>=pd.Timestamp('2022-01-03'))&(q.date<=pd.Timestamp('2026-02-03'))];assert len(q.ticker.unique())==17
 dates=pd.DatetimeIndex(sorted(q.date.unique()));pivot=lambda c:q.pivot(index='date',columns='ticker',values=c).reindex(dates).fillna(0).to_numpy(float)
 net=(pivot('g_close')-pivot('cost')).sum(axis=1)/17;expo=abs(pivot('pos')).sum(axis=1)/17
 net_series[s]=pd.Series(net,index=dates)
 cd=np.r_[1,np.diff(dates.values).astype('timedelta64[D]').astype(float)];annual=rate.reindex(dates).ffill().bfill().to_numpy();rf=annual/365
 total=net+np.maximum(0,1-expo)*rf*cd-np.maximum(0,expo-1)*(annual+.02)/365;ex=total-rf*cd
 sharpe=float(ex.mean()*math.sqrt(252)/total.std(ddof=1));d=ex-ex.mean();m2=np.mean(d*d);sk=np.mean(d**3)/m2**1.5;ku=np.mean(d**4)/m2**2
 dsrs=[]
 for distinct in (False,True):
  trials=gate.drop_duplicates(s.lower())[s+'_sharpe'] if distinct else gate[s+'_sharpe'];var=float(np.var(trials,ddof=1));nd=statistics.NormalDist()
  for n in (131,2907):
   sr=sharpe/math.sqrt(252);sr0=math.sqrt(var/252)*((1-.5772156649015329)*nd.inv_cdf(1-1/n)+.5772156649015329*nd.inv_cdf(1-1/(n*math.e)))
   dsrs.append({'distinct':distinct,'N':n,'trials':len(trials),'variance':var,'SR0_annual':sr0*math.sqrt(252),'DSR':nd.cdf((sr-sr0)*math.sqrt(len(ex)-1)/math.sqrt(1-sk*sr+(ku-1)*sr*sr/4))})
 years=4+34/365;mass=[];unrounded=[];legacy252=[]
 for _,g in q.groupby('ticker'):
  g=g.sort_values('date');v=float(g.entries.iloc[1:].sum());mass.append(round(v/years,1));unrounded.append(v/years);legacy252.append(round(v/(len(g)/252),1))
 result[s]={'T':len(ex),'sharpe_unrounded':sharpe,'skew':float(sk),'kurt_nonexcess':float(ku),'DSR':dsrs,'entry_mass_calendar_rounded_mean17':float(np.mean(mass)),'entry_mass_calendar_unrounded_mean17':float(np.mean(unrounded)),'entry_mass_session252_rounded_mean17':float(np.mean(legacy252)),'physical_number_of_trades':'UNKNOWN from blended weighted entry-mass','producer_entry_mass':main['periods']['main'][s]['tpy_capital']}
a,b=net_series['S3'].align(net_series['S4'],join='inner');corr=float(np.corrcoef(a,b)[0,1])
assert before=={str(p):sha(p) for p in sources},'source changed during check'
m={'MAIN_net_after_cost_no_RF_correlation':{'pearson':corr,'sessions':len(a),'period':['2022-01-03','2026-02-03'],'definition':'daily equal17 sum(g_close-cost)/17; inner dates; NO RF'},'input_sha256':before,'source_before_after_exact':True,'sign':counts,'excluded_missing_exd':sorted(set(missing)),'opening131_metadata_overlay':overlay,'DSR_and_entries':result,'ROOTwrites':False,'models':0,'raw_price_reads':0}
(OUT/'RESULT.json').write_text(json.dumps(m,indent=2,ensure_ascii=False)+'\n');print(json.dumps(m,ensure_ascii=False))

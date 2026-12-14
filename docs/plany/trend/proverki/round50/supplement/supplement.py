# coding: utf-8
"""Only already-opened131 S3h/A2 and same TRAIN pair; no RAW or models."""
import argparse,hashlib,json,math,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend');HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True;sys.path.insert(0,str(ROOT/'scripts/trend'))
import cel_run as R
import cel_metr as M
import cel_kal as K
import cel_itog_lib as L
import chest_k2 as CK
INPUT=Path('/tmp/ROUND50_TRAIN_INPUTS_FULL154.json')
PINS={'MAIN_S3':('/tmp/ROUND50_A2_ACTUAL/S3.parquet','884ceec7adf65261c2033c7370a749136f59a6b7ec5b9339c6d239f10df10eec'),'MAIN_S4':('/tmp/ROUND50_A2_ACTUAL/S4.parquet','bc9218affa45efd9c52829694e8a1ebe622348fc6d1383512668e1d9d9cb3339'),'TRAIN_S3':(str(ROOT/'docs/plany/trend/cel/S3-H1-N50-MN-L-f0+xd+hh126a63top3wNu+dv/daily.parquet'),'c23902d96518dfbe15d7998a1d25dd104892061e24baa3906e2377a738138c2d'),'TRAIN_S4':('/tmp/ROUND50_PRODUCER_ACTUAL/G50A-a2+dv.parquet','fbe74e8fad317f7ae0c86aea9c8b9e45d4a7bbf18151e24280bc5c80e128533d')}
RF=ROOT/'docs/plany/trend/a_itog/stavka_dissertacii.csv';RF_SHA='6b220f114359893b50bd6e595f5ba1df8976d448998f999595f55d665dac06c7'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def sh(total,excess):
 sd=float(np.std(total,ddof=1)) if len(total)>1 else 0.
 return float(np.mean(excess)*math.sqrt(252)/sd) if len(total)>=30 and sd>1e-12 else None

def sliced(w,ps,take,years,annual=True):
 rows=np.flatnonzero(take);rets=[];expos=[];dd=[];wr=[]
 for j in range(17):
  ii=rows[w.M[rows,j]];p=w.P[ii,j];net=w.G[ii,j]-w.Ct[ii,j]
  if not len(ii):rets.append(0.);expos.append(0.);dd.append(0.);wr.append(0.);continue
  rets.append(round(float(net.sum()*100/years),2) if annual else float(net.sum()*100))
  expos.append(round(float(np.mean(abs(p)))*100,1));eq=np.cumsum(net/w.scale);dd.append(-round(float(np.max(np.maximum.accumulate(eq)-eq))*100,2));active=abs(p)>0
  wr.append(round(float((net[active]>0).mean()*100),1) if active.any() else 0.)
 return dict(sessions=int(take.sum()),years=years if annual else None,sharpe=sh(ps['tot'][take],ps['ex'][take]),ret_calendar_pct=float(np.mean(rets)) if annual else None,ret_period_pct=None if annual else float(np.mean(rets)),expo_mean17_pct=float(np.mean(expos)),expo_portfolio_pct=float(np.mean(ps['expo'][take])*100) if take.any() else 0.,dd_mean17_pct=float(np.mean(dd)),wr_orig17=float(np.mean(wr)),cash_clock='FULL_ORIGINAL_DAILY_CALENDAR_THEN_SUBSET_NO_REMOVED_YEAR_RF_GAP')

def per_strategy(w,rate,mode):
 ps=L.port_series(w,np.ones(len(w.dates),bool),rate);dates=pd.DatetimeIndex(w.dates)
 totalyears=7. if mode=='TRAIN' else K.cal_years(2022,2026,'2026-02-03')
 out=dict(whole=sliced(w,ps,np.ones(len(dates),bool),totalyears),years={})
 for year in sorted(set(dates.year)):
  take=np.asarray(dates.year==year);partial=(year==2026)
  out['years'][str(year)]=sliced(w,ps,take,None if partial else 1.,annual=not partial)
 if mode=='MAIN':
  out['2022_2025']=sliced(w,ps,np.asarray(dates.year<=2025),4.)
  out['without2023']=sliced(w,ps,np.asarray(dates.year!=2023),totalyears-1)
 else:
  out['halves']={'2015_2018':sliced(w,ps,np.asarray(dates.year<=2018),4.),'2019_2021':sliced(w,ps,np.asarray(dates.year>=2019),3.)}
 return out,ps

def corr(a,b):
 idx,ia,ib=np.intersect1d(a['dates'].values,b['dates'].values,return_indices=True)
 def one(key):
  x=a[key][ia];y=b[key][ib];return float(np.corrcoef(x,y)[0,1]) if min(np.std(x),np.std(y))>0 else None
 return dict(n=len(idx),net_after_fees_no_RF=one('net'),total_with_cash_RF=one('tot'),excess=one('ex'))

def calculate(out):
 assert sha(RF)==RF_SHA
 inp=json.loads(INPUT.read_bytes());rateinfo=inp['rate'];assert sha(rateinfo['path'])==rateinfo['sha256'];tr=json.loads(Path(rateinfo['path']).read_bytes());trainrate=pd.Series(tr['values'],index=pd.DatetimeIndex(tr['dates']),name=tr['series_name'],dtype=tr['series_dtype'])
 rr=pd.read_csv(RF);mainrate=pd.Series(rr.stavka_annual.to_numpy(),index=pd.DatetimeIndex(rr.date),name='key_rate')
 snapshots={};wides={}
 for key,(path,h) in PINS.items():
  assert sha(path)==h;wc,wn=R.load_series(path);assert np.isfinite(wc.G).all() and len(M.D.TICKERS)==17
  cutoff=np.datetime64('2021-12-31' if key.startswith('TRAIN') else '2026-02-04');assert not (wc.dates>=cutoff).any();snapshots[key]=dict(path=path,sha256=h);wides[key]=wc
 result=dict(kind='SUPPLEMENT_SELECTED_OPEN131_ONLY',opening=131,inputs=snapshots,report_RF=ref(RF),TRAIN_RF=rateinfo,strategy_metrics={},correlation={},DSR={},RAW_reads=0,new_models=0,ROOTwrites=False,no_new_strategy_evaluation=True)
 portfolios={}
 for mode,rate in (('TRAIN',trainrate),('MAIN',mainrate)):
  result['strategy_metrics'][mode]={}
  for strat in ('S3','S4'):
   data,ps=per_strategy(wides[mode+'_'+strat],rate,mode);result['strategy_metrics'][mode][strat]=data;portfolios[mode+'_'+strat]=ps
  result['correlation'][mode]=corr(portfolios[mode+'_S3'],portfolios[mode+'_S4'])
 gate=ROOT/'docs/plany/trend/cel/vorota.csv';cols=['num','s3','s4','S3_sharpe','S4_sharpe'];trials=pd.read_csv(gate,usecols=cols)
 assert trials.num.tolist()==list(range(1,len(trials)+1)) and len(trials) in (130,131)
 actual=json.loads(Path('/tmp/ROUND50_A2_ACTUAL/RESULT.json').read_bytes())
 if len(trials)==130:
  trials=pd.concat([trials,pd.DataFrame([dict(num=131,s3=inp['opening_pairs'][-1][0],s4='G50A-a2+dv',S3_sharpe=actual['periods']['main']['S3']['sharpe'],S4_sharpe=actual['periods']['main']['S4']['sharpe'])])],ignore_index=True)
 for strat in ('S3','S4'):
  ps=portfolios['MAIN_'+strat];alltrials=trials[strat+'_sharpe'].to_numpy(float)
  unique=trials.drop_duplicates(strat.lower())[strat+'_sharpe'].to_numpy(float)
  result['DSR'][strat]={}
  for label,vec in (('all_opening_rows',alltrials),('distinct_named_points_reference',unique)):
   result['DSR'][strat][label]={str(n):L.dsr(ps,vec,n_trials=n) for n in (131,2907)}
  result['DSR'][strat]['annual_trial_sharpe_vector']=alltrials.tolist()
 result['DSR_protocol']=dict(source='cel_svodk.dsr_best -> cel_itog_lib.dsr -> chest_k2.dsr',N=[131,2907],T='actual MAIN sessions',SR='mean(excess)*sqrt252/std(total,ddof1), unrounded',V='sample variance annual stored opening Sharpes /252',moments='population central moments of daily excess; kurtosis non-excess',gamma=CK.EULER,formula='SR0=sqrt(V)*[(1-gamma)*PhiInv(1-1/N)+gamma*PhiInv(1-1/(N*e))]; DSR=Phi((SRdaily-SR0)*sqrt(T-1)/sqrt(1-skew*SRdaily+(kurt-1)*SRdaily^2/4))',trials_metadata=ref(gate),virtual_row131='actual saved RESULT appended only if ROOT CSV still130; no ROOT write')
 assert all(sha(p)==h for p,h in PINS.values())
 result['script']=ref(__file__);p=Path(out)
 with p.open('x') as h:json.dump(result,h,sort_keys=True,indent=2,allow_nan=False);h.write('\n')
 print('RESULT',p,sha(p))
 return result

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert a.out.resolve().is_relative_to(Path('/tmp').resolve());calculate(a.out)
if __name__=='__main__':main()

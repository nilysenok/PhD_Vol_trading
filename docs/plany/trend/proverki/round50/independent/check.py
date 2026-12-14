"""Compare completed ONEA2 MAIN result JSON; no row/RAW/model/other candidate IO."""
import argparse,hashlib,json
from pathlib import Path
D=Path('/tmp/trend50_independent_main_A2_actual/result.json');A=Path('/tmp/ROUND50_A2_ACTUAL/RESULT.json')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
 assert sha(D)=='cd46c36e0208480c02a53363ffde538e3f368fc2b0c107ab881ec33ad8237b23'
 assert sha(A)=='5c4015f507758176b7bfd715576fe0ad3606dfa20ba85c2e1a62e8feccac2872'
 d=json.loads(D.read_bytes());a=json.loads(A.read_bytes());assert d['candidate']==a['candidate']=='G50A-a2+dv'
 errors={};max_error=0.
 for period,ak,dk in [('MAIN','main','primary_MAIN'),('2022_2025','2022_2025','primary_2022_2025')]:
  for strat in ('S3','S4'):
   x=a['periods'][ak][strat];y=d[strat][dk];e={k:abs(x[k]-y[v]) for k,v in [('sharpe','sharpe'),('ret_calendar','calendar_return'),('dd','dd'),('wr_orig','original17')]}
   for v in e.values():assert v<=1e-11
   assert a['periods'][ak]['all8']==d['period_goals'][period]['all8'];errors[period+'_'+strat]=e;max_error=max(max_error,*e.values())
 for strat in ('S3','S4'):
  x=a['periods']['main'][strat];y=d[strat]['MAIN_detail'];nexty=d[strat]['next_MAIN_detail'];e={k:abs(x[k]-y[v]) for k,v in [('expo','exposure_mean17'),('ret252','return_252')]};e['next_sharpe']=abs(x['sharpe_next']-nexty['sharpe']);assert max(e.values())<=1e-11;errors['MAIN_diagnostic_'+strat]=e
  x=a['raw_diagnostic'][strat];y=d['raw_paired_diagnostic'][strat]['metrics'];e={k:abs(x[k]-y[v]) for k,v in [('sharpe','sharpe'),('ret_calendar','calendar_return'),('dd','dd'),('wr_orig','original17')]};assert max(e.values())<=1e-11;errors['RAW_'+strat]=e
 x=d['source_contributions']['MAIN'];fee=sum(v['fees_pct'] for v in x.values());assert abs(fee-a['periods']['main']['S4']['fees_pct'])<=1e-11
 assert d['caps']['max_portfolio_exposure']<=1+1e-9 and d['caps']['max_perstock_exposure']<=.5+1e-9
 assert d['period_goals']['MAIN']['all8'] is True and d['period_goals']['2022_2025']['all8'] is False
 r=dict(status='PASS_ACTUAL_INDEPENDENT_ONE_MAIN50_A2_PRIMARY8_OF8',independent=dict(path=str(D),sha256=sha(D)),producer=dict(path=str(A),sha256=sha(A)),candidate='G50A-a2+dv',primary_MAIN_all8=True,secondary_2022_2025_goals_passed=7,secondary_limitation='fixedS3 calendar return15.785882352941178<16.4; MAIN and2022_2025 separately disclosed',comparisons=errors,max_PRIMARY_absolute_error=max_error,source_fees_D_T_sum_matches_producer=True,annual_without2023_in_independent_result=True,raw_paired_saved_diagnostic_only=True,actual_MAIN_DATA_replay_in_this_checker=0,actual_new_models=0,actual_RAW_reads=0,ROOTwrites=0,X_evaluated=False)
 with args.out.open('x') as h:json.dump(r,h,sort_keys=True,indent=2,allow_nan=False);h.write('\n')
 print(str(args.out),sha(args.out))
if __name__=='__main__':main()

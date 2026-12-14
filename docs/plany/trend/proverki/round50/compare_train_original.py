"""Compare completed saved TRAIN result JSON only; no rows/RAW/model/MAIN."""
import argparse,hashlib,json
from pathlib import Path
A=Path('/tmp/ROUND50_PRODUCER_ACTUAL/RESULT.json');D=Path('/tmp/trend50_independent_full154/result.json')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
 assert sha(A)=='a13582c6a130cf8d7b5f20a1575291e8a056f3cd4549d05b50dec1a74f5823af'
 assert sha(D)=='55d6dd1d5083c3f54b0637d61c148c42908dda7d79f0cf23afaca252d7c8b771'
 a=json.loads(A.read_bytes());d=json.loads(D.read_bytes());assert a['kind']=='ACTUAL_TRAIN50_SAVED_ONLY' and a['started']==a['completed']==12 and len(a['rows'])==len(d['points'])==12
 errors={};rows=[]
 for x,y in zip(a['rows'],d['points']):
  assert (x['family'],x['a'],'dv' if x['dv'] else 'raw')==tuple(y['key']) and x['num']==y['num']
  got=x['metrics'];exp=y['metrics']['full'];e={}
  for k,v in [('sharpe','sharpe'),('ret_calendar','calendar_return'),('dd','dd'),('wr_orig','original17')]:e[k]=abs(got[k]-exp[v])
  e.update(sharpe_h1=abs(got['sharpe_h1']-y['metrics']['h1']['sharpe']),sharpe_h2=abs(got['sharpe_h2']-y['metrics']['h2']['sharpe']),sharpe_next=abs(got['sharpe_next']-y['metrics']['next']['sharpe']),K=abs(x['K_orig']-y['K']),mera=abs(got['mera_orig']-y['measure']),ret252=abs(got['ret252']-exp['legacy_diagnostics']['ret252']))
  for label,col in [('D_native','source_cost_D_pct'),('T_native','source_cost_T_pct')]:e[col]=abs(x[col]-y['fees'][label]/17*100)
  e['total_fees_pct']=abs(got['fees_pct']-y['fees']['total_native']/17*100)
  for k,v in e.items():assert v<=1e-11,(x['name'],k,v);errors[k]=max(errors.get(k,0),v)
  assert (x['dv'] and got['eligible'])==y['eligible']
  rows.append(dict(name=x['name'],num=x['num'],eligible_dv=y['eligible'],absolute_errors=e))
 expected={f:'G50'+v[0]+'-a'+str(v[1])+'+dv' for f,v in d['selected'].items()}
 assert a['selection']['named']==expected and a['selection']['history_complete'] is True and not a['selection']['pending'] and not d['missing_history']
 assert all(len(x['historical_overlap'])==154 and not any(v['blocked'] for v in x['historical_overlap']) for x in d['points'] if x.get('historical_overlap'))
 r=dict(status='PASS_ACTUAL_PRODUCER50_VS_INDEPENDENT_ALL12_TRAIN',producer=dict(path=str(A),sha256=sha(A)),independent=dict(path=str(D),sha256=sha(D)),points_checked=12,max_absolute_errors=errors,rows=rows,selection=expected,U6_independent_complete_comparisons_per_selected=154,history_complete=True,pending={},comparison_tolerance=1e-11,actual_new_calculations_on_saved_rows=0,actual_RAW_or_MAIN_reads=0,actual_new_models=0,ROOTwrites=0,MAIN_GO=False)
 with args.out.open('x') as h:json.dump(r,h,sort_keys=True,indent=2,allow_nan=False);h.write('\n')
 print(str(args.out),sha(args.out))
if __name__=='__main__':main()

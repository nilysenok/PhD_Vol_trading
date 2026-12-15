"""Frozen S51-A source-level comparison only, never reads author code."""
import csv,json,hashlib,datetime
from pathlib import Path
HERE=Path(__file__).resolve().parent;AUTHOR=HERE.parents[1]/'sources/s51a'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def records(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def hashes(p):
 out={}
 for line in p.read_text().splitlines():
  h,n=line.split(None,1);out[n.strip()]=h
 return out
def main():
 for n,h in hashes(HERE/'FROZEN_OWN.sha256').items():assert sha(HERE/n)==h
 af=hashes(AUTHOR/'FROZEN_2.sha256')
 whitelist=('FROZEN_1.sha256','events_repeat.jsonl','coverage.csv','levels.csv','YEARLY.txt')
 for n in whitelist:assert sha(AUTHOR/n)==af[n]
 first=hashes(AUTHOR/'FROZEN_1.sha256');assert sha(AUTHOR/'pin.csv')==first['pin.csv']
 source=json.loads((HERE/'out_05/SOURCE_LOCK.json').read_bytes())['inputs']
 with (AUTHOR/'pin.csv').open(newline='') as f:pin=list(csv.reader(f))
 assert len(pin)==len(source)==20
 for r,p in zip(source,pin):assert [r['release'],r['capture'],r['url'],r['sha256']]==p
 own=records(HERE/'out_05/FREQUENCIES.csv');other=records(AUTHOR/'levels.csv')
 def mapping(rows):
  out={}
  for r in rows:
   k=r['release'],int(r['year']),int(r['rate8'])
   assert k not in out;out[k]=(r['capture'],r['availability_utc'],int(r['count']))
  return out
 om,am=mapping(own),mapping(other);differences=[]
 for k in sorted(om.keys()|am.keys()):
  if om.get(k)!=am.get(k):differences.append(dict(release=k[0],year=k[1],rate8=k[2],own=om.get(k),author=am.get(k)))
 oc={r['release']:r for r in records(HERE/'out_05/COVERAGE.csv')};ac={r['release']:r for r in records(AUTHOR/'coverage.csv')}
 assert set(oc)==set(ac) and len(oc)==20
 count_diff=[]
 for release,r in oc.items():
  a=ac[release]
  for k in ('capture','availability_utc','sha256'):assert r[k]==a[k]
  assert r['status']=='raster_verified_two_resolutions' and a['status']=='resolved'
  assert int(r['step_rate8'])==int(a['unit']) and int(a['unresolved'])==0
  n0,n1=int(r['n_current']),int(r['n_next'])
  if (n0,n1)!=(int(a['n0']),int(a['n1'])):count_diff.append(dict(release=release,own=[n0,n1],author=[int(a['n0']),int(a['n1'])]))
  d=(datetime.date.fromisoformat(r['availability_utc'][:10])-datetime.date.fromisoformat(release)).days
  assert d==int(a['delay_days'])
 result=dict(status='FAIL_REPRODUCIBILITY' if differences or count_diff else 'PASS_S51_A',
  own_rows=len(own),author_rows=len(other),own_markers=sum(int(r['count']) for r in own),author_markers=sum(int(r['count']) for r in other),
  differences=differences,count_differences=count_diff,source_rows_equal=20,source_SHA_capture_availability_equal=True,
  both_freezes_verified=True,author_implementation_read=False,source_text_reopened=False,new_forecasts=0,new_losses=0,
  author_freeze_sha256=sha(AUTHOR/'FROZEN_2.sha256'))
 with (HERE/'COMPARISON_01.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()

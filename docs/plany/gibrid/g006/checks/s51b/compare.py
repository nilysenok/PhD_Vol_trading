"""Offline S51-B audit against immutable independent raster out_05."""
import csv,json,hashlib,datetime,math,re,ast
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent;OWN=HERE.parent/'s51a';AUTHOR=HERE.parents[1]/'sources/s51b';OLD=AUTHOR.parent/'s51a'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def csvrows(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def hashes(p):
 return {n.strip():h for h,n in (line.split(None,1) for line in p.read_text().splitlines())}
def key(r):return r['release'],int(r['year']),int(r['rate8'])
def mapping(rows):
 out={}
 for r in rows:
  assert key(r) not in out;out[key(r)]=(r['capture'],r['availability_utc'],int(r['count']))
 return out
def main():
 assert load(HERE/'SYNTHETIC_LOCK.json')['status']=='PASS'
 for n,h in hashes(OWN/'FROZEN_OWN.sha256').items():assert sha(OWN/n)==h
 for n,h in load(OWN/'VERDICT_MANIFEST.json').items():assert sha(OWN/n)==h
 assert load(OWN/'COMPARISON_01.json')['status']=='FAIL_REPRODUCIBILITY'
 frozen=hashes(AUTHOR/'FROZEN_1.sha256')
 for n in ('PIN.sha256','coverage.csv','levels.csv','YEARLY.txt','events.jsonl'):assert sha(AUTHOR/n)==frozen[n]
 assert sha(AUTHOR/'levels.csv')=='aa5c48038a4e9ac9fd9a90719356ddf7a36dc5b08c1d7da932d00589ea48abcf'
 pinlock=hashes(AUTHOR/'PIN.sha256')
 for n in ('PLAN.md','pin.csv','TEST01.txt','TEST02.txt'):assert sha(AUTHOR/n)==pinlock[n]
 sources=load(OWN/'out_05/SOURCE_LOCK.json')['inputs'];source={r['release']:r for r in sources}
 with (AUTHOR/'pin.csv').open(newline='') as f:pin=list(csv.reader(f))
 assert len(pin)==20
 for r,fields in zip(sources,pin):assert [r['release'],r['capture'],r['url'],r['sha256']]==fields
 own=csvrows(OWN/'out_05/FREQUENCIES.csv');new=csvrows(AUTHOR/'levels.csv')
 om,nm=mapping(own),mapping(new);assert om==nm and len(nm)==215
 assert len({(r,y) for r,y,q in nm})==40
 assert sum(v[2] for v in nm.values())==660
 assert all(v[2]>0 for v in nm.values())
 oc={r['release']:r for r in csvrows(OWN/'out_05/COVERAGE.csv')};nc={r['release']:r for r in csvrows(AUTHOR/'coverage.csv')}
 assert set(oc)==set(nc)==set(source)
 for release,r in nc.items():
  o=oc[release]
  for field in ('capture','availability_utc','sha256'):assert r[field]==o[field]
  assert r['status']=='resolved' and o['status']=='raster_verified_two_resolutions'
  assert int(r['n0'])==int(o['n_current']) and int(r['n1'])==int(o['n_next'])
  assert int(r['accepted'])==int(r['n0'])+int(r['n1']) and int(r['unresolved'])==0 and int(r['attempts'])==1
  assert int(r['unit'])==int(o['step_rate8'])==(2 if release<'2014-09-01' else 1)
  capture=datetime.datetime.strptime(r['capture'],'%Y%m%d%H%M%S').date()
  avail=capture+datetime.timedelta(days=2)
  assert r['availability_utc']==avail.isoformat()+'T00:00:00Z'
  assert int(r['delay_days'])==(avail-datetime.date.fromisoformat(release)).days
  assert int(r['in_year'])==int(avail.year==int(release[:4]))
  assert float(r['residual_rate8'])<=int(r['unit'])/4
 # Recompute the exported vector witness from geometric metadata, no author functions.
 events=[json.loads(line) for line in (AUTHOR/'events.jsonl').read_text().splitlines()]
 assert len(events)==20;max_res=0.;negative_geometry=[]
 for event in events:
  assert len(event)==3;release,status,g=event;assert status=='resolved'
  expected=source[release]
  for field,sk in (('sha','sha256'),('url','url'),('capture','capture')):assert g[field]==expected[sk]
  year=int(release[:4]);centres=g['centres'];gap=g['gap'];base=g['base'];scale=g['scale'];step=2 if release<'2014-09-01' else 1
  assert len(centres)==2 and gap>0 and scale>0
  assert len({tuple(c) for c in g['glyphs']})==len(g['glyphs'])
  rebuilt=Counter()
  for x,y,width in g['glyphs']:
   assert width>0;dist=[abs(x-c) for c in centres];column=min(range(2),key=lambda j:dist[j])
   assert dist[column]+width/2<gap/2 and y+width/2<g['lower_limit']
   q=8*(base-y)/scale;nearest=math.floor(q/step+.5)*step;res=abs(q-nearest)
   assert res<=step/4;max_res=max(max_res,res)
   rebuilt[(year+column,nearest)]+=1
   if nearest<0:negative_geometry.append(dict(release=release,year=year+column,rate8=nearest,x_offset=dist[column],width=width,below_zero_points=y-base,residual=res))
  expected_hist={(y,q):v[2] for (r,y,q),v in nm.items() if r==release}
  assert dict(rebuilt)==expected_hist
  assert sum(rebuilt.values())==int(nc[release]['accepted'])
  assert [sum(n for (yy,q),n in rebuilt.items() if yy==year+j) for j in range(2)]==g['totals']
 assert len(negative_geometry)==2 and all(r['release']=='2015-09-17' and r['rate8']==-1 for r in negative_geometry)
 # Original A remains a failed source-level extraction; B changes exactly two keys.
 oldfreeze=hashes(OLD/'FROZEN_2.sha256');assert sha(OLD/'levels.csv')==oldfreeze['levels.csv']
 old=mapping(csvrows(OLD/'levels.csv'));assert len(old)==213 and all(nm[k]==v for k,v in old.items())
 added=sorted(nm.keys()-old.keys());assert added==[('2015-09-17',2015,-1),('2015-09-17',2016,-1)]
 assert all(nm[k][2]==1 for k in added)
 comp=csvrows(AUTHOR/'COMPARE.csv');assert len(comp)==40
 changed=0
 for row in comp:
  release,year=row['release'],int(row['year']);oldkeys=[k for k in old if k[:2]==(release,year)];newkeys=[k for k in nm if k[:2]==(release,year)]
  assert int(row['old'])==sum(old[k][2] for k in oldkeys) and int(row['new'])==sum(nm[k][2] for k in newkeys)
  assert int(row['same_rows'])==len(oldkeys)
  newbelow=sum(nm[k][2] for k in newkeys if k not in old and k[2]<0)
  assert int(row['new_below'])==newbelow
  assert row['status']==('signed' if newbelow else 'same');changed+=bool(newbelow)
 assert changed==2
 year_rows=[]
 for year in range(2014,2019):
  rs=sorted(r for r in nc if r.startswith(str(year)))
  year_rows.append(dict(year=year,releases=len(rs),in_year=sum(int(nc[r]['in_year']) for r in rs),
   current=sum(int(nc[r]['n0']) for r in rs),next=sum(int(nc[r]['n1']) for r in rs),
   delays=[int(nc[r]['delay_days']) for r in rs],new_keys=sum(k[0].startswith(str(year)) for k in added)))
 text=(AUTHOR/'YEARLY.txt').read_text().splitlines();assert len(text)==6
 for r,line in zip(year_rows,text[:5]):
  m=re.fullmatch(r'(\d+) (\d+) (\d+) (\d+) (\d+) (\[.*?\]) (\[.*?\])',line);assert m
  assert list(map(int,m.groups()[:5]))==[r['year'],r['releases'],r['in_year'],r['current'],r['next']]
  assert list(map(int,ast.literal_eval(m.group(6))))==r['delays'] and ast.literal_eval(m.group(7))==[]
 assert max_res<=.005398
 result=dict(status='PASS_S51_B_EXTRACTION',levels_compared=215,columns_compared=40,documents_compared=20,markers=660,markers_each_term=330,
  added_keys=[list(k) for k in added],unchanged_A_keys=213,changed_columns=2,unchanged_columns=38,source_versions_dates_equal=True,
  old_A_failure_preserved=True,own_out05_unchanged=True,negative_vector_witness=negative_geometry,yearly=year_rows,
  network_requests=0,author_code_read=False,source_PDF_read=False,new_forecasts=0,new_losses=0,
  documentary_limit='PIN/PLAN attest pre-query registration; author implementation and execution internals are not inspected',
  author_freeze_sha256=sha(AUTHOR/'FROZEN_1.sha256'))
 with (HERE/'COMPARISON.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()

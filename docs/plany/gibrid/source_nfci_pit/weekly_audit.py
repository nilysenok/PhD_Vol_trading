"""Offline audit; no network and no model outcomes."""
import csv,datetime as dt,hashlib,json,math,sys
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent;W=R/'weekly';MOS=ZoneInfo('Europe/Moscow')

def main():
 manifest=json.loads((W/'manifest.json').read_text());full='--partial' not in sys.argv
 expected={(s,(dt.date(2014,1,3)+dt.timedelta(days=7*k)).isoformat()) for k in range(313) for s in ('NFCI','ANFCI')}
 keys={(m['series'],m['vintage_date']) for m in manifest};assert len(keys)==len(manifest)
 assert keys<=expected
 if full:assert keys==expected
 assert sum(m['bytes'] for m in manifest)<=2000000
 snapshots=[];numbers={};adjacent=[]
 for m in sorted(manifest,key=lambda x:(x['series'],x['vintage_date'])):
  body=(W/'bodies'/m['file']).read_bytes();assert m['status']==200 and m['passed']
  assert len(body)==m['bytes']<=10000 and hashlib.sha256(body).hexdigest()==m['sha256']
  assert m['url']==m['final_url'] and m['url'].startswith('https://alfred.stlouisfed.org/graph/alfredgraph.csv?')
  a=list(csv.reader(body.decode('utf-8-sig').splitlines()));assert a[0]==['observation_date',m['series']+'_'+m['vintage_date'].replace('-','')]
  values={};missing=[]
  for date,value in a[1:]:
   assert date not in values and m['cosd']<=date<=m['coed']
   assert dt.date.fromisoformat(date).weekday()==4
   if value in ('','.'):missing.append(date);values[date]=None
   else:values[date]=float(value);assert math.isfinite(values[date])
  numeric={d:x for d,x in values.items() if x is not None};key=(m['series'],m['vintage_date']);numbers[key]=numeric
  d=dt.date.fromisoformat(m['vintage_date']);upper=dt.datetime.combine(d+dt.timedelta(days=1),dt.time(12),tzinfo=dt.timezone.utc)
  assert m['clock_upper_bound_utc']==upper.isoformat()
  assert upper.astimezone(MOS).date()<d+dt.timedelta(days=2)
  snapshots.append(dict(series=m['series'],vintage_date=m['vintage_date'],earliest_moscow_origin=m['earliest_moscow_origin'],last_observation=max(values,default=''),last_value=values[max(values)] if values and values[max(values)] is not None else np.nan,rows=len(values),missing_count=len(missing),bytes=len(body)))
 for series in ('NFCI','ANFCI'):
  previous=None
  for row in [r for r in snapshots if r['series']==series]:
   values=numbers[series,row['vintage_date']]
   if previous is not None:
    common=values.keys()&old.keys();changed=[d for d in common if values[d]!=old[d]]
    adjacent.append(dict(series=series,from_vintage=previous,to_vintage=row['vintage_date'],common=len(common),revised=len(changed),new_observations=len(values.keys()-old.keys()),max_abs_revision=max([abs(values[d]-old[d]) for d in changed],default=0)))
   previous=row['vintage_date'];old=values
 result=dict(responses=len(manifest),complete=full,bytes=sum(m['bytes'] for m in manifest),missing_cells=sum(r['missing_count'] for r in snapshots),horizon_model_data_read=False,source_model_admission=False)
 if full:
  pd.DataFrame(snapshots).to_csv(W/'snapshots.csv',index=False);pd.DataFrame(adjacent).to_csv(W/'adjacent_revisions.csv',index=False)
  (W/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result))
if __name__=='__main__':main()

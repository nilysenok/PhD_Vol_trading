"""Bounded Friday vintage collection. Import performs no network operations."""
import concurrent.futures,csv,datetime as dt,hashlib,io,json,math,sys,urllib.parse,urllib.request
from pathlib import Path
R=Path(__file__).resolve().parent/'weekly'
BUDGET=2000000

def calendar():
 start=dt.date(2014,1,3)
 return [(s,(start+dt.timedelta(days=7*k)).isoformat()) for k in range(313) for s in ('NFCI','ANFCI')]

def validate(row,body):
 assert row['status']==200,('http_status',row['status'])
 assert len(body)<=10000
 assert row['final_url']==row['url'],('redirect',row['final_url'])
 assert hashlib.sha256(body).hexdigest()==row['sha256']
 text=body.decode('utf-8-sig');values=list(csv.reader(io.StringIO(text)))
 assert values and values[0]==['observation_date',row['series']+'_'+row['vintage_date'].replace('-','')],('header',values[:1])
 observations=[];seen=set();missing=[]
 for fields in values[1:]:
  assert len(fields)==2,fields
  date,value=fields;assert dt.date.fromisoformat(date).weekday()==4
  assert row['cosd']<=date<=row['coed'] and date not in seen,date
  seen.add(date);observations.append(date)
  if value in ('','.'):missing.append(date)
  else:assert math.isfinite(float(value))
 assert observations==sorted(observations) and len(observations)<=4
 return dict(rows=len(observations),missing_dates=missing,last_observation=max(observations,default=None))

def fetch(pair):
 series,date=pair;d=dt.date.fromisoformat(date);start=(d-dt.timedelta(days=21)).isoformat()
 url='https://alfred.stlouisfed.org/graph/alfredgraph.csv?'+urllib.parse.urlencode(dict(id=series,vintage_date=date,cosd=start,coed=date))
 name=f'{series}_{date}.csv';body=b'';status=None;final=url;headers={};error=None
 try:
  with urllib.request.urlopen(url,timeout=30) as f:body=f.read(10001);status=f.status;final=f.url;headers=dict(f.headers)
 except Exception as e:
  status=getattr(e,'code',None);error=type(e).__name__+': '+str(e)
  if getattr(e,'headers',None) is not None:headers=dict(e.headers)
  if hasattr(e,'read'):body=e.read(10001)
 row=dict(series=series,vintage_date=date,cosd=start,coed=date,url=url,final_url=final,headers=headers,status=status,file=name,bytes=len(body),sha256=hashlib.sha256(body).hexdigest(),retrieved_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),clock_upper_bound_utc=(dt.datetime.combine(d+dt.timedelta(days=1),dt.time(12),tzinfo=dt.timezone.utc)).isoformat(),earliest_moscow_origin=(d+dt.timedelta(days=2)).isoformat(),error=error)
 (R/'bodies'/name).write_bytes(body)
 try:
  assert error is None,error
  row.update(validate(row,body));row['passed']=True
 except Exception as e:row['passed']=False;row['validation_error']=type(e).__name__+': '+str(e)
 return row

def save(records):
 p=R/'manifest.json';tmp=R/'manifest.new'
 tmp.write_text(json.dumps(records,indent=2)+'\n');tmp.replace(p)

def main():
 R.mkdir(exist_ok=True);(R/'bodies').mkdir(exist_ok=True)
 p=R/'manifest.json';records=json.loads(p.read_text()) if p.exists() else []
 if '--check' in sys.argv:
  assert len(records)==626
  assert {(r['series'],r['vintage_date']) for r in records}==set(calendar())
  assert sum(r['bytes'] for r in records)<=BUDGET
  for r in records:
   assert r['passed'];validate(r,(R/'bodies'/r['file']).read_bytes())
  print('PASS: 626 bounded Friday vintage responses');return
 assert all(r['passed'] for r in records),'Prior STOP requires explicit investigation; no automatic retry'
 done={(r['series'],r['vintage_date']) for r in records}
 pairs=calendar()
 for chunk in range(13):
  tasks=[q for q in pairs[chunk*52:(chunk+1)*52] if q not in done]
  if not tasks:continue
  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
   pending={};iterator=iter(tasks)
   for _ in range(2):
    q=next(iterator,None)
    if q is not None:pending[pool.submit(fetch,q)]=q
   stopped=False
   while pending:
    complete,_=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
    for future in complete:
     q=pending.pop(future);row=future.result();records.append(row);save(records)
     if not row['passed'] or sum(r['bytes'] for r in records)>BUDGET:stopped=True
     print(len(records),row['series'],row['vintage_date'],row['status'],row['bytes'],row['passed'],flush=True)
     if not stopped:
      q=next(iterator,None)
      if q is not None:pending[pool.submit(fetch,q)]=q
   if stopped:raise SystemExit('STOP: request/validation/budget failure; see manifest, no retries')
  print('CHUNK',chunk+1,'complete',len(records),'bytes',sum(r['bytes'] for r in records),flush=True)
 (R/'STATUS.json').write_text(json.dumps(dict(collection_passed=True,responses=len(records),bytes=sum(r['bytes'] for r in records),source_model_admission=False),indent=2)+'\n')
if __name__=='__main__':main()

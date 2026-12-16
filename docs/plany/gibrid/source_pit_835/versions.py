import base64,csv,datetime as dt,hashlib,io,json,sys,urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo
R=Path(__file__).resolve().parent
LIMIT=2000000

def digest(body):return base64.b32encode(hashlib.sha1(body).digest()).decode().rstrip('=')
def parse(body):
 lines=body.decode('utf-8-sig',errors='strict').splitlines()
 k=next(i for i,s in enumerate(lines) if s.strip().lower().replace(' ','')=='date,vvix')
 out={};duplicates=0;missing=[]
 for row in csv.reader(lines[k+1:]):
  if not row or not row[0].strip():continue
  date=dt.datetime.strptime(row[0].strip(),'%m/%d/%Y').date().isoformat()
  if not row[1].strip():missing.append(date);continue
  val=float(row[1]);assert val>0 and val<float('inf')
  duplicates+=date in out
  assert date not in out or out[date]==val
  out[date]=val
 assert out
 return out,duplicates,missing

def main():
 rows=json.loads((R/'cdx_0.txt').read_text())[1:];records=[];total=0;previous=None;changes=[]
 (R/'versions').mkdir(exist_ok=True)
 for ix,(stamp,original,status,mime,sha) in enumerate(rows):
  name='replay_first.csv' if ix==0 else f'versions/{stamp}.csv';path=R/name
  url=f'https://web.archive.org/web/{stamp}id_/{original}'
  if '--check' in sys.argv or '--offline-build' in sys.argv:
   old=json.loads((R/'versions.json').read_text())[ix];final=old['final_url'];body=path.read_bytes()
  elif ix==0:
   old=json.loads((R/'replay.json').read_text());final=old['final_url'];body=path.read_bytes()
  else:
   with urllib.request.urlopen(url,timeout=35) as f:body=f.read(min(200001,LIMIT-total+1));final=f.url
   path.write_bytes(body)
  total+=len(body);assert total<=LIMIT and len(body)<=200000
  assert f'/web/{stamp}id_/' in final,(stamp,final)
  assert digest(body)==sha,(stamp,digest(body),sha)
  values,dup,missing=parse(body)
  assert max(values)<f'{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}' or max(values)==f'{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}'
  if previous is not None:
   common=previous.keys()&values.keys();changed=[d for d in common if previous[d]!=values[d]]
   changes.append(dict(capture_utc=stamp,common=len(common),changed=len(changed),max_abs=max([abs(previous[d]-values[d]) for d in changed],default=0.)))
  previous=values
  records.append(dict(capture_utc=stamp,original=original,url=url,final_url=final,file=name,bytes=len(body),sha1=sha,sha256=hashlib.sha256(body).hexdigest(),rows=len(values),duplicates=dup,missing_dates=missing,first=min(values),last=max(values)))
  print(stamp,len(body),len(values),max(values),flush=True)
 if '--check' in sys.argv:
  old=json.loads((R/'versions.json').read_text());assert records==old
  assert changes==json.loads((R/'revisions.json').read_text())
 else:
  (R/'versions.json').write_text(json.dumps(records,indent=2)+'\n');(R/'revisions.json').write_text(json.dumps(changes,indent=2)+'\n')
 coverage=[]
 for date in ['2014-08-01','2015-01-01','2015-01-12','2016-01-01','2018-01-01']:
  origin=dt.date.fromisoformat(date)
  cutoff=dt.datetime.fromisoformat(date).replace(tzinfo=ZoneInfo('Europe/Moscow'))
  eligible=[r for r in records if dt.datetime.strptime(r['capture_utc'],'%Y%m%d%H%M%S').replace(tzinfo=dt.timezone.utc).astimezone(ZoneInfo('Europe/Moscow')).date()<origin]
  last=eligible[-1] if eligible else None
  coverage.append(dict(origin_date=date,rule="capture_date_Moscow < origin_date",cutoff_moscow=cutoff.isoformat(),capture_utc=last['capture_utc'] if last else None,last_row=last['last'] if last else None,row_age_calendar_days=(cutoff.date()-dt.date.fromisoformat(last['last'])).days if last else None))
 if '--check' in sys.argv:assert coverage==json.loads((R/'coverage.json').read_text())
 else:(R/'coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')
 print('PASS',len(records),'versions',total,'bytes')
if __name__=='__main__':main()

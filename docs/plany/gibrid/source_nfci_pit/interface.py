"""Typed source metadata only; this module does not grant model admission."""
from dataclasses import dataclass
import csv,datetime as dt,hashlib,io,json,math
from pathlib import Path
from typing import Optional
R=Path(__file__).resolve().parent/'weekly'
class IncompleteCollection(RuntimeError):pass
class SourceNotAdmitted(RuntimeError):pass

@dataclass(frozen=True)
class SourceMetadata:
 origin:dt.date
 series:str
 required_friday:dt.date
 earliest_origin:dt.date
 observation_date:Optional[dt.date]
 value:Optional[float]
 known:bool
 observation_age_days:Optional[int]
 vintage_age_days:int
 body_sha:str


def required_friday(origin):
 if not isinstance(origin,dt.date) or isinstance(origin,dt.datetime):raise TypeError('origin must be a civil date')
 cut=origin-dt.timedelta(days=2)
 return cut-dt.timedelta(days=(cut.weekday()-4)%7)

class MetadataArchive:
 def __init__(self,directory=R,*,manifest_path=None):
  self.directory=Path(directory)
  self.manifest_path=Path(manifest_path) if manifest_path is not None else self.directory/'manifest.json'
  records=json.loads(self.manifest_path.read_text())
  self.records={(r['series'],r['vintage_date']):r for r in records}
  if len(self.records)!=len(records):raise ValueError('duplicate source keys')
 def metadata_state(self,origin,series):
  if series not in ('NFCI','ANFCI'):raise ValueError('unsupported source')
  friday=required_friday(origin);key=(series,friday.isoformat())
  if key not in self.records:raise IncompleteCollection('Required calendar snapshot not collected: '+str(key))
  r=self.records[key]
  if not r['passed']:raise IncompleteCollection('Snapshot request failed: '+str(key))
  body=(self.directory/'bodies'/r['file']).read_bytes()
  if hashlib.sha256(body).hexdigest()!=r['sha256']:raise ValueError('body hash changed')
  a=list(csv.reader(io.StringIO(body.decode('utf-8-sig'))))
  if a[0]!=['observation_date',series+'_'+friday.strftime('%Y%m%d')]:raise ValueError('wrong vintage header')
  observations=[]
  for date,text in a[1:]:
   d=dt.date.fromisoformat(date)
   if d.weekday()!=4 or not r['cosd']<=date<=r['coed']:raise ValueError('wrong observation window')
   if text in ('','.'):value=None
   else:
    value=float(text)
    if not math.isfinite(value):raise ValueError('non-finite unmarked source value')
   observations.append((d,value))
  if len({d for d,_ in observations})!=len(observations):raise ValueError('duplicate observations')
  last,value=max(observations,key=lambda x:x[0]) if observations else (None,None)
  earliest=friday+dt.timedelta(days=2)
  if earliest>origin:raise ValueError('source clock violation')
  return SourceMetadata(origin,series,friday,earliest,last,value,value is not None,(origin-last).days if last else None,(origin-friday).days,r['sha256'])
 def model_states(self,*args,**kwargs):
  raise SourceNotAdmitted('Metadata parsing is not source-model admission; full independent audit is pending')

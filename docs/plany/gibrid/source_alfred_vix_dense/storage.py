"""Append-only worker intent/results. Cookie values stay in local_headers only."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os
from .contract import GateError,IncompleteCollection,MAX_TOTAL,key,require,url
from .gates import validate


def atomic(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    require(not path.exists(),'immutable destination exists: '+path.name)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    os.link(tmp,path);tmp.unlink()

def dump(path,obj):atomic(path,(json.dumps(obj,indent=2,default=str)+'\n').encode())
def now():return datetime.now(timezone.utc).isoformat()

class Ledger:
    def __init__(self,root):self.root=Path(root)
    def path(self,kind,row,ext='json'):return self.root/kind/(key(row)+'.'+ext)
    def existing(self,row):
        result=self.path('results',row)
        if result.exists():
            record=json.loads(result.read_text())
            intent=self.path('intents',row)
            require(intent.exists(),'completed result lacks request intent')
            trace=json.loads(intent.read_text())
            require(trace.get('key')==key(row) and trace.get('request')==url(row),'intent/request mismatch')
            for k,v in dict(key=key(row),origin=row['origin'],series=row['series'],vintage=row['vintage']).items():
                require(record.get(k)==v,'persisted result key mismatch')
            expected=self.path('bodies',row,'csv')
            require(record.get('body')==str(expected.relative_to(self.root)),'persisted body path')
            blob=expected.read_bytes()
            require(hashlib.sha256(blob).hexdigest()==record['body_sha256'] and len(blob)==record['bytes'],'persisted body SHA/size')
            require(record.get('source_model_admission') is False and record.get('predictor_admission') is False,'source admission changed')
            if record['status_kind']=='ACCEPTED':
                validate(row,dict(requested_url=record['requested_url'],final_url=record['final_url'],
                    status=record['status'],headers=record['headers'],body=blob,error=record.get('error')))
            return record
        leftovers=[self.path('intents',row),self.path('bodies',row,'csv')]
        if any(p.exists() or p.with_name(p.name+'.tmp').exists() for p in leftovers):
            raise IncompleteCollection('NO_COLLECTION_INFLIGHT: '+key(row))
        return None
    def total_bytes(self):
        captured=sum(p.stat().st_size for p in (self.root/'bodies').glob('*') if p.is_file())
        excess=0
        for path in (self.root/'results').glob('*.json'):
            r=json.loads(path.read_text())
            excess+=max(0,r.get('observed_body_bytes',r['bytes'])-r['bytes'])
        return captured+excess
    def begin(self,row):
        require(self.existing(row) is None,'attempt already exists')
        dump(self.path('intents',row),dict(key=key(row),request=url(row),started_utc=now(),status='INFLIGHT'))
    def finish(self,row,response,mode='NETWORK',number=None):
        body=response.get('body',b'');headers=response.get('headers',{})
        raw_path=self.path('local_headers',row)
        dump(raw_path,headers)
        body_path=self.path('bodies',row,'csv');atomic(body_path,body)
        public={k:v for k,v in headers.items() if k.lower() not in ('set-cookie','set-cookie2')}
        record={k:v for k,v in response.items() if k not in ('body','headers')}
        record.update(key=key(row),mode=mode,origin=row['origin'],series=row['series'],
            vintage=row['vintage'],body=str(body_path.relative_to(self.root)),bytes=len(body),
            body_sha256=hashlib.sha256(body).hexdigest(),headers=public,
            observed_body_bytes=max(len(body),int(response.get('partial_bytes_reported',0))),
            raw_headers_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
            status_kind='REJECTED',source_model_admission=False,predictor_admission=False)
        try:
            stats=validate(row,response,**({'number':number} if number else {}))
            record.update(status_kind='ACCEPTED',statistics={k:v for k,v in stats.items() if k!='points'})
        except Exception as e:record['gate_failure']=type(e).__name__+': '+str(e)
        dump(self.path('results',row),record)
        require(self.total_bytes()<=MAX_TOTAL,'total body budget exceeded')
        return record
    def checkpoint(self,obj):
        directory=self.root/'checkpoints';directory.mkdir(parents=True,exist_ok=True)
        name=f'{len(list(directory.glob("*.json"))):06d}.json'
        dump(directory/name,obj)

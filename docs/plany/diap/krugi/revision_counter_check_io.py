"""B publication capacity with A+B physical byte accounting; no scientific reductions."""
import hashlib,io,json,os,shutil
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd


def canonical(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def digest(data):return hashlib.sha256(data).hexdigest()


def require(ok,message):
    if not ok:raise ValueError(message)


def sync(path):
    fd=os.open(path,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


def write(path,data,reserve=65536):
    require(shutil.disk_usage(path.parent).free>=len(data)+reserve,'Insufficient publication capacity')
    with path.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    sync(path.parent)


def append(path,value):
    with path.open('ab') as f:f.write((canonical(value)+'\n').encode());f.flush();os.fsync(f.fileno())
    sync(path.parent)


def publish(out,callback,metadata):
    out=Path(out);out.mkdir(exist_ok=False);sync(out.parent);journal=out/'journal.jsonl';append(journal,dict(status='START',utc=datetime.now(timezone.utc).isoformat(),**metadata))
    terminal_started=False
    try:
        tables=callback();records={};hashes={}
        for name,frame in sorted(tables.items()):
            require(len(name)==1 and name.isupper() and name.isascii(),'Table name');payload=frame.to_parquet(index=False,compression='zstd');filename=name+'.parquet';write(out/filename,payload)
            hashes[filename]=digest(payload);records[name]=dict(rows=len(frame),bytes=len(payload),columns=list(frame),dtypes=[str(x) for x in frame.dtypes])
        manifest=dict(status='PASS',role=metadata.get('role','independent'),stage=metadata.get('stage','A'),ids=metadata.get('ids',[]),inputs=metadata.get('inputs',{}),ref=metadata.get('ref',{}),ref_reasons=metadata.get('ref_reasons',{}),pairs=tables.get('V',pd.DataFrame()).attrs.get('pairs',{}),sha256=hashes,tables=records,metadata=metadata,target_bytes=metadata.get('target_bytes',20000000),orient_total_bytes=25000000,total_bytes=0,combined_bytes=0)
        terminal=dict(status='SUCCESS',unit=metadata.get('unit','run'),manifest_sha256='0'*64,utc=datetime.now(timezone.utc).isoformat())
        base=sum(p.stat().st_size for p in out.iterdir())+len((canonical(terminal)+'\n').encode())
        for _ in range(5):
            manifest['total_bytes']=base+len((canonical(manifest)+'\n').encode());manifest['combined_bytes']=manifest['total_bytes']+metadata.get('market_A_bytes',0)
        manifest['exceeds_target']=manifest['total_bytes']>manifest['target_bytes']
        for _ in range(5):
            manifest['total_bytes']=base+len((canonical(manifest)+'\n').encode());manifest['combined_bytes']=manifest['total_bytes']+metadata.get('market_A_bytes',0)
        payload=(canonical(manifest)+'\n').encode();write(out/'manifest.json',payload);terminal['manifest_sha256']=digest(payload)
        require(sum(p.stat().st_size for p in out.iterdir())+len((canonical(terminal)+'\n').encode())==manifest['total_bytes'],'Publication size accounting')
        terminal_started=True;append(journal,terminal);return manifest
    except BaseException as e:
        if not terminal_started:append(journal,dict(status='INTERRUPTED' if isinstance(e,(KeyboardInterrupt,SystemExit)) else 'ERROR',unit=metadata.get('unit','run'),type=type(e).__name__,message=str(e)))
        raise


def load(out):
    out=Path(out).resolve(strict=True);m=json.loads((out/'manifest.json').read_bytes());require(m['status']=='PASS','Publication status');records={}
    events=[json.loads(s) for s in (out/'journal.jsonl').read_text().splitlines()];require(events[0]['status']=='START' and events[-1]['status']=='SUCCESS','Publication journal')
    require(events[-1]['manifest_sha256']==digest((out/'manifest.json').read_bytes()),'Manifest SHA')
    for name,r in m['tables'].items():
        filename=name+'.parquet';p=out/filename;require(p.resolve(strict=True)==p and p.is_file(),'Unsafe table path');data=p.read_bytes()
        require(len(data)==r['bytes'] and digest(data)==m['sha256'][filename],'Publication table SHA');frame=pd.read_parquet(io.BytesIO(data))
        require(len(frame)==r['rows'] and list(frame)==r['columns'] and [str(x) for x in frame.dtypes]==r['dtypes'],'Publication schema');records[name]=frame
    require(sum(p.stat().st_size for p in out.iterdir())==m['total_bytes'],'Publication physical sizes');return records

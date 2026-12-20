"""С5-07. Только журнал и 44 опубликованные сводки. Без открытия торговых книг."""
import gzip
import json
import os
import subprocess
import sys
import zlib
from datetime import datetime, timezone
from io import BytesIO

from audit_c131 import unique
from audit_s507_study import (COUNT, FILES, FOLDER, HERE, MIB, SIZES, decode,
                              demand, digest, lines, read, signature)

ROOT=HERE/'S5/report07'
STEM='published507_R_01'
ACT='a1e5db6a34ef2a2b6a612dc46b23779763548bd57a09f5d4eee1d7feae219ba7'
STUDY='fd04b5aa90a3b9face03ae21b6958b53fcf1420bd03523f3e29c3b158fa1553c'
GRANT='54381cff7e4f89c44dac7bb8810fc3dcc3a01c58597dbfc45cd64d473e693a67'
TRIAL='2fd47227ed70daf39726926e7686bb193ef617fd92fe8a7c05e7fc2b1883f654'
CODE='206ba816f65b79e41bbdc47fd5175686be667b5d760a9c2f8847a51b518c224f'
PUBLIC='0f734ffa2cfd2cdae43f0cb71baa6a964ed844fd64a8c6d576d4bf0365d84685'
EXTRA=dict(stage=12,adjustment=6,fronts=288)


def payload(blob,rec):
    demand(set(rec)=={'sha','plain_sha','bytes','plain_bytes','rows'} and all(
           type(rec[k]) is int for k in ('bytes','plain_bytes','rows')),'record types')
    n=rec['plain_bytes']
    demand(0<n<=64*MIB and 0<len(blob)==rec['bytes']<=16*MIB and digest(blob)==rec['sha']
           and blob[:10]==bytes.fromhex('1f8b08000000000002ff'),'gzip header')
    parser=zlib.decompressobj(31)
    raw=parser.decompress(blob,n+1)
    demand(parser.eof and not parser.unconsumed_tail and not parser.unused_data and
           len(raw)==n and digest(raw)==rec['plain_sha'] and raw.endswith(b'\n'),'single stream')
    file=BytesIO()
    with gzip.GzipFile(filename='',fileobj=file,mode='wb',mtime=0,compresslevel=9) as f:
        f.write(raw)
    demand(file.getvalue()==blob,'recompress')
    first,*parts=raw.splitlines()
    head=decode(first)
    names=head['columns']
    demand(set(head)=={'columns','rows'} and type(head['rows']) is int and head['rows']==rec['rows']
           and len(parts)<=499 and isinstance(names,list) and names and
           all(type(k) is str and k for k in names) and len(set(names))==len(names),'layout')
    rows=0
    for part in parts:
        group=json.loads(part,object_pairs_hook=unique)
        demand(isinstance(group,list) and group and all(isinstance(row,list)
               and len(row)==len(names) for row in group),'width')
        json.dumps(group,allow_nan=False)
        rows+=len(group)
    demand(rows==rec['rows'],'count')
    return rows


def signed(path,rev,pin):
    prefix='docs/otchety/strategy40/'
    buf=read(path,pin)
    obj=rev+':'+prefix+str(path.relative_to(HERE))
    demand(buf==subprocess.check_output(['git','show',obj],cwd=HERE),'Git '+obj)
    return buf


def check():
    grant=decode(signed(ROOT/'release01.json','e4091ca34',ACT))
    demand(grant==dict(N=21082,mode='R',round='S507',trial='01',decision='GO',calls=0,
           grant=GRANT,count=COUNT,audit=STUDY,method=CODE,test=TRIAL),'scope')
    study=lines(signed(FOLDER/'study507_R_01.jsonl','99066fd8b',STUDY))
    manifests=[{k:v['rows'] for k,v in r['files'].items()} for r in study if r['event']=='PUBLISHED']
    demand(len(manifests)==2 and manifests[0]==manifests[1] and set(manifests[0])==FILES
           and SIZES.items()<=manifests[0].items() and study[-1]['event']=='SUCCESS','study')
    dims=dict(manifests[0],**EXTRA)
    beginning,terminal=lines(signed(ROOT/(STEM+'.jsonl'),'c1c1aa20f',PUBLIC))
    demand(beginning['event']=='START' and beginning['calls']==terminal['calls']==0
           and beginning['scope']==grant and beginning['release']==ACT
           and signature(beginning['code'])==CODE and beginning['cap']==16*MIB
           and beginning['reserve']==10240*MIB and terminal['event']=='SUCCESS'
           and terminal['graph']=='AGREE' and terminal['edge_changes']==terminal['coordinates']==0,
           'release')
    files=terminal['files']
    folder=ROOT/STEM
    paths={k:folder/(k+'.jsonl.gz') for k in dims}
    demand(set(files)==set(paths) and set(paths.values())==set(folder.iterdir()),'44 files')
    used=65536
    for k,path in paths.items():
        size=path.stat()
        used+=max(size.st_size,size.st_blocks*512)+4096
        demand(used<=16*MIB and size.st_size==files[k]['bytes'] and
               digest(read(path))==files[k]['sha'],'file budget or SHA')
    demand(terminal['used']==terminal['charged']==used and
           terminal['total']==used+study[-1]['total']<=64*MIB,'bytes')
    for k,path in paths.items():
        demand(payload(read(path,files[k]['sha']),files[k])==dims[k],'publication size '+k)
    demand(all(digest(read(path))==files[k]['sha'] for k,path in paths.items()),'stability')
    return dict(files=len(files),rows=sum(dims.values()),manifest=signature(files),
                plain=sum(r['plain_bytes'] for r in files.values()),used=used,total=terminal['total'])


def main():
    demand(sys.argv[1:]==[PUBLIC],'approval')
    with (HERE/'s507_release_01.jsonl').open('xb') as log:
        def record(event,**fields):
            row=dict(utc=datetime.now(timezone.utc).isoformat(),calls=0,event=event,**fields)
            log.write((json.dumps(row,sort_keys=True)+'\n').encode())
            log.flush()
            os.fsync(log.fileno())
            print(row,flush=True)
        record('START',source=PUBLIC,grant=ACT,study=STUDY,code=digest(read(HERE/'audit_s507_release.py')))
        try:
            result=check()
        except BaseException as e:
            record('STOP',cause=str(e)[:250])
            raise
        record('PASS',**result)


if __name__=='__main__':
    main()

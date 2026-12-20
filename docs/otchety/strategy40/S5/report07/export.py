"""One release per accepted synthetic study. Neither market data nor trading APIs are used."""
import io
import gzip
import zlib
import json
import os
import shutil
import signal
import sys
import pandas as pd
from s507.storage import TEMP,HERE,checked_bytes,digest,parse_entry,ROLES,require,MIB,packed,directory_sync
from control05_scores import emit
from study07 import graph
from study07.source import code as study_code,VERSION,SYNTH
from study05.quota import release_limit
from study07.runner import TABLES,verify_files,journal
from study07.signs import report
from study.measure import compare
from report07.cuts import review

HOME=HERE/'report07'
FIX=dict(cash='e7968ab1bddf25e51e584f0e3f1e6cc673788cfabc4f93f9df8e4eb7db1784a7',
         positive='1da71dbf9ebc1529f45e3476e2026f90455cf298c1e889ef61c2f500335aee87',
         matrix='39c94feaa3de9ce234fdc294b7ea339e48698f031a8e05ab8353d96dc4a3e5dd')
PIN='ed4071851ea31f00f913a8a686265ba8eef5a62e0db4db95e9917b7e08eef326'
RESERVE=(9*1024+256)*MIB
LIMIT=16*MIB
ALL=TABLES|{'fronts','adjustment','stage'}


def code():
    items={p.name:digest(checked_bytes(p)) for p in [*HOME.glob('*.py'),HOME/'FORMAT.md']}
    items['compression']=[sys.version,zlib.ZLIB_VERSION,zlib.ZLIB_RUNTIME_VERSION,9,0,'']
    return items


def binding(mode,num):
    require(mode in FIX and num=='01' and all(v and len(v)==64 for v in FIX.values()),'synthetic releases only')
    return dict(mode=mode,trial=VERSION[mode],num=num,audit=FIX[mode],N=None,round='S507',calls=0)


def study(mode):
    log,root=journal(mode,VERSION[mode])
    buf=checked_bytes(log)
    require(digest(buf)==FIX[mode],'study hash')
    rows=list(map(parse_entry,buf.splitlines()))
    first,last=rows[0],rows[-1]
    require(first['event']=='START' and first['mode']==mode and first['num']==VERSION[mode] and
        first['pin']==SYNTH[mode] and first['code']==study_code() and digest(packed(first['code']))==PIN and
        last['event']=='SUCCESS' and all(v['calls']==0 for v in rows),'study binding')
    manifests={r['role']:r['files'] for r in rows if r['event']=='PUBLISHED'}
    require(list(manifests)==list(ROLES) and all(set(m)==TABLES for m in manifests.values()),'publication')
    return root,manifests,last


def source(mode,root,manifests,end):
    verify_files(root,manifests)
    output={}
    for role,manifest in manifests.items():
        tables={}
        for key in sorted(TABLES):
            raw=checked_bytes(root/role/(key+'.parquet'))
            require(digest(raw)==manifest[key]['sha256'],'table '+key)
            frame=pd.read_parquet(io.BytesIO(raw))
            require(frame.columns.is_unique and len(frame)==manifest[key]['rows'],'length '+key)
            tables[key]=frame
        require(report(mode,tables)==end['signs'],'proof of signs')
        output[role]=tables
    strict=graph.verify(output)
    require(strict==end['graph'] and len(strict)==288,'graph evidence')
    pairs=pd.DataFrame([dict(a=q['a'],b=q['b'],edge=q['edge'],
                          **{'sign_'+k:q['signs'][i] for i,k in enumerate(graph.AXES)},
                          **{r+'_'+k:q[r][i] for r in ROLES for i,k in enumerate(graph.AXES)})
                         for q in strict])
    maximum=compare(*output.values())
    require(maximum==end['maximum'],'role differences')
    derived=[review(x) for x in output.values()]
    compare(*derived)
    verify_files(root,manifests)
    tables=dict(output['author'],**derived[0],fronts=pairs)
    require(set(tables)==ALL and len(tables)==44,'aggregate inventory')
    return tables


def lines(frame):
    def pack(row):
        return json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'
    values=frame.to_dict('split')
    require(frame.columns.is_unique and list(frame.index)==list(range(len(frame))),'table keys')
    yield pack({'columns':values['columns'],'rows':len(frame)})
    stride=max(16,(len(frame)+498)//499)
    for start in range(0,len(frame),stride):
        group=[[None if pd.isna(item) else item for item in row] for row in values['data'][start:start+stride]]
        yield pack(group)


def directory(mode,num):
    binding(mode,num)
    root=TEMP/('published507_'+mode+'_'+num)
    return root,root.with_suffix('.jsonl')


def compress(raw):
    stream=io.BytesIO()
    with gzip.GzipFile(filename='',mode='wb',fileobj=stream,compresslevel=9,mtime=0) as writer:
        require(writer.write(raw)==len(raw),'short gzip')
    return stream.getvalue()


def check_form(blob,info):
    n=info['plain_bytes']
    require(type(n) is int and 0<n<=MAX_RAW and len(blob)==info['bytes'] and
            digest(blob)==info['sha'],'gzip binding')
    decoder=zlib.decompressobj(zlib.MAX_WBITS+16)
    # Positive max_length prevents a zero value from selecting an unlimited decode.
    raw=decoder.decompress(blob,n)
    require(decoder.eof and not decoder.unconsumed_tail and not decoder.unused_data and
            len(raw)==n and digest(raw)==info['plain_sha'] and compress(raw)==blob,
            'payload binding')
    require(raw.endswith(b'\n'),'line ending')
    head,*pieces=raw.splitlines()
    header=json.loads(head)
    names=header['columns']
    require(set(header)=={'columns','rows'} and isinstance(names,list) and names and
            len(names)==len(set(names)) and all(isinstance(k,str) for k in names) and
            type(info['rows']) is int and info['rows']>=0 and header['rows']==info['rows'] and
            len(pieces)<=499,'line inventory')
    count=0
    for v in pieces:
        group=json.loads(v)
        require(isinstance(group,list) and group and all(isinstance(row,list) and
                len(row)==len(names) for row in group),'row width')
        count+=len(group)
    require(count==info['rows'],'record count')
    return raw


MAX_RAW=64*MIB


def record(raw,n):
    blob=compress(raw)
    info=dict(rows=n,bytes=len(blob),sha=digest(blob),plain_bytes=len(raw),plain_sha=digest(raw))
    require(check_form(blob,info)==raw,'gzip round trip')
    return blob,info


def verify(root,files):
    require(root.resolve()==root and set(files)==ALL and
            {p.name for p in root.iterdir()}=={k+'.jsonl.gz' for k in files},'release folder')
    for k,item in files.items():
        raw=checked_bytes(root/(k+'.jsonl.gz'))
        check_form(raw,item)


def prior_usage(mode,num,frozen):
    prior=0
    for other in FIX:
        if other==mode:
            break
        root,path=directory(other,num)
        begin,end=map(parse_entry,checked_bytes(path).splitlines())
        require(begin['event']=='START' and begin['scope']==binding(other,num) and
                begin['code']==frozen and begin['inputs']==FIX and end['event']=='SUCCESS' and end['charged']>0 and
                begin['calls']==end['calls']==0 and end['used']==prior+end['charged'],'incomplete sibling')
        verify(root,end['files'])
        prior=end['used']
    return prior


def run(mode,num):
    spec=binding(mode,num)
    folder,log=directory(mode,num)
    require(TEMP.resolve()==TEMP and not os.path.lexists(log) and not os.path.lexists(folder),'reuse')
    frozen=code()
    emit(log,'START',code=frozen,scope=spec,study=PIN,inputs=FIX,cap=LIMIT,reserve=RESERVE)
    try:
        require(shutil.disk_usage(TEMP).free>RESERVE+LIMIT,'storage')
        prior=prior_usage(mode,num,frozen)
        consumed={k:study(k) for k in FIX}
        def enforce(n):
            return release_limit([record[2] for record in consumed.values()],prior,n,3)
        enforce(65536)
        frames=source(mode,*consumed[mode])
        plain={k:''.join(lines(df)).encode() for k,df in sorted(frames.items())}
        require(all(len(raw.splitlines())<=500 for raw in plain.values()),'line budget')
        prepared={k:record(raw,len(frames[k])) for k,raw in plain.items()}
        blobs={k:v[0] for k,v in prepared.items()}
        enforce(65536+sum(len(v)+8192 for v in blobs.values()))
        used,files=prior+65536,{}
        folder.mkdir()
        directory_sync(TEMP)
        for key,raw in blobs.items():
            used+=len(raw)+4096
            enforce(used-prior)
            require(shutil.disk_usage(TEMP).free>RESERVE+len(raw)+4096,'free space')
            file=folder/(key+'.jsonl.gz')
            with file.open('xb') as f:
                require(f.write(raw)==len(raw),'short report')
                f.flush()
                os.fsync(f.fileno())
            used+=max(0,file.stat().st_blocks*512-len(raw))
            enforce(used-prior)
            require(checked_bytes(file)==raw and shutil.disk_usage(TEMP).free>RESERVE,'report write')
            files[key]=prepared[key][1]
        directory_sync(folder)
        verify(folder,files)
        terminal=dict(used=used,charged=used-prior,files=files,
                      graph='AGREE',edge_changes=0,coordinates=0,total=enforce(used-prior))
        require(frozen==code() and study(mode)==consumed[mode],'drift')
        require(max(log.stat().st_size,512*log.stat().st_blocks)+len(packed(terminal))+
                max(4096,512*folder.stat().st_blocks)+8192<65536,'service budget')
    except BaseException as e:
        emit(log,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
        raise
    emit(log,'SUCCESS',**terminal)
    print(mode,digest(checked_bytes(log)),sum(v['rows'] for v in files.values()),used,flush=True)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])

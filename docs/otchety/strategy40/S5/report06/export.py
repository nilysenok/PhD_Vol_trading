"""One release per accepted synthetic study. Neither market data nor trading APIs are used."""
import io
import json
import os
import shutil
import signal
import sys
import pandas as pd
from s506.storage import TEMP,HERE,checked_bytes,digest,parse_entry,ROLES,require,MIB,packed,directory_sync
from control05_scores import emit
from study06 import graph
from study06.source import code as study_code,VERSION,SYNTH
from study05.quota import release_limit
from study06.runner import TABLES,verify_files,journal
from study06.signs import report
from study.measure import compare
from report06.cuts import review

HOME=HERE/'report06'
FIX=dict(cash='200c9d8604a26b6263b4bd4c2fef865150b790f83981f59a1daf36cb192286c5',
         positive='7400caa34fc390381bc4834fd22c37c6e3be419dc71c159e6012b458c6ff8ac2',
         matrix='c9f3bff67ca5627b332cec70e1cc71d6aa0e87ae6e93bc950ab065037b90ecbd')
PIN='04d0d5a6b1276c7e6e7e4a1edcd238d291f78b1ed989191515ed085d52f5dc28'
RESERVE=(9*1024+256)*MIB
LIMIT=16*MIB
ALL=TABLES|{'fronts','adjustment','stage'}


def code():
    return {p.name:digest(checked_bytes(p)) for p in [*HOME.glob('*.py'),HOME/'FORMAT.md']}


def binding(mode,num):
    require(mode in FIX and num=='01','synthetic releases only')
    return dict(mode=mode,trial=VERSION[mode],num=num,audit=FIX[mode],N=None,round='S506',calls=0)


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
    require(set(tables)==ALL and len(tables)==38,'aggregate inventory')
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
    root=TEMP/('published506_'+mode+'_'+num)
    return root,root.with_suffix('.jsonl')


def verify(root,files):
    require(root.resolve()==root and set(files)==ALL and
            {p.name for p in root.iterdir()}=={k+'.jsonl' for k in files},'release folder')
    for k,item in files.items():
        raw=checked_bytes(root/(k+'.jsonl'))
        require(len(raw)==item['bytes'] and digest(raw)==item['sha'],'changed aggregate')


def prior_usage(mode,num,frozen):
    prior=0
    for other in FIX:
        if other==mode:
            break
        root,path=directory(other,num)
        begin,end=map(parse_entry,checked_bytes(path).splitlines())
        require(begin['event']=='START' and begin['scope']==binding(other,num) and
                begin['code']==frozen and end['event']=='SUCCESS' and end['charged']>0 and
                begin['calls']==end['calls']==0 and end['used']==prior+end['charged'],'incomplete sibling')
        verify(root,end['files'])
        prior=end['used']
    return prior


def run(mode,num):
    spec=binding(mode,num)
    folder,log=directory(mode,num)
    require(TEMP.resolve()==TEMP and not os.path.lexists(log) and not os.path.lexists(folder),'reuse')
    frozen=code()
    emit(log,'START',code=frozen,scope=spec,study=PIN,cap=LIMIT,reserve=RESERVE)
    try:
        require(shutil.disk_usage(TEMP).free>RESERVE+LIMIT,'storage')
        prior=prior_usage(mode,num,frozen)
        consumed={k:study(k) for k in FIX}
        def enforce(n):
            return release_limit([record[2] for record in consumed.values()],prior,n,3)
        enforce(65536)
        frames=source(mode,*consumed[mode])
        blobs={k:''.join(lines(df)).encode() for k,df in sorted(frames.items())}
        require(all(len(raw.splitlines())<=500 for raw in blobs.values()),'line budget')
        enforce(65536+sum(len(v)+8192 for v in blobs.values()))
        used,files=prior+65536,{}
        folder.mkdir()
        directory_sync(TEMP)
        for key,raw in blobs.items():
            used+=len(raw)+4096
            enforce(used-prior)
            require(shutil.disk_usage(TEMP).free>RESERVE+len(raw)+4096,'free space')
            file=folder/(key+'.jsonl')
            with file.open('xb') as f:
                require(f.write(raw)==len(raw),'short report')
                f.flush()
                os.fsync(f.fileno())
            used+=max(0,file.stat().st_blocks*512-len(raw))
            enforce(used-prior)
            require(checked_bytes(file)==raw and shutil.disk_usage(TEMP).free>RESERVE,'report write')
            files[key]=dict(rows=len(frames[key]),bytes=len(raw),sha=digest(raw))
        directory_sync(folder)
        verify(folder,files)
        require(frozen==code() and study(mode)==consumed[mode] and log.stat().st_size<16384,'drift')
    except BaseException as e:
        emit(log,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
        raise
    emit(log,'SUCCESS',used=used,charged=used-prior,files=files,
         graph='AGREE',edge_changes=0,coordinates=0,total=enforce(used-prior))
    print(mode,digest(checked_bytes(log)),sum(v['rows'] for v in files.values()),used,flush=True)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])

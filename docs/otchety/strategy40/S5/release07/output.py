"""One fixed release implementation, with a memory-only rehearsal of three artificial pairs."""
import io
import os
from pathlib import Path
import shutil
import signal
import sys
import pandas as pd
from control05_scores import emit
from strict07 import bound
from report07 import export
from s507.storage import (HERE,TEMP,ROLES,checked_bytes,parse_entry,digest,packed,require,
                          MIB,directory_sync)
from study05.quota import total_previous,release_limit

HOME=HERE/'release07'
TEST=HOME/'memory01.jsonl'
METHOD='0ca360b1006ffdf53a5080c17d3230563ed6e60f06bbfba13c43134f523b1222'
STUDY_TEST='1de8db02abadb3fb132d580851f7e2a1c4d58960a56a36bbd3e9ff7544768964'
FIX=dict(cash='ecae768ab68a9316e247c25bea2deb0cb30c8d1c89c6474357c70a76362fb8f0',
         positive='40a23933c3714967859a7146f7b685e64f4fce584420a92bb50b13c05380e224',
         matrix='61cb518affea3be1895e8993b042a1d4cc2993a18de5cd3ff1937afb14c60527')
RESERVE=(1+9)*1024*MIB
LIMIT=16*MIB
STEM='published507_R_01'


def code():
    original=bound.code()
    require(digest(packed(original))==METHOD,'frozen study')
    include=sorted([*HOME.glob('*.py'),*HOME.glob('*.md')])
    return dict(modules={p.name:digest(checked_bytes(p)) for p in include},
                report=original['output'],study=METHOD,witness=STUDY_TEST,publications=FIX,
                analyses=export.FIX)


def load(root,manifest):
    require(set(manifest)==set(ROLES),'full role set')
    export.verify_files(root,manifest)
    result={}
    for role in ROLES:
        tables={}
        for name,info in manifest[role].items():
            data=bound.pinned(root/role/(name+'.parquet'),info['sha256'])
            frame=pd.read_parquet(io.BytesIO(data))
            require(frame.columns.is_unique and len(frame)==info['rows'],'table length')
            tables[name]=frame
        result[role]=tables
    return result


def encode(tables):
    require(set(tables)==export.ALL,'release set')
    blobs,records={},{}
    for k,frame in sorted(tables.items()):
        raw=''.join(export.lines(frame)).encode()
        require(0<len(raw)<=export.MAX_RAW and len(raw.splitlines())<=500,'serialization limits')
        data,info=export.record(raw,len(frame))
        require(export.check_form(data,info)==raw and data[:10]==bytes.fromhex('1f8b08000000000002ff'),
                'gzip encoding')
        blobs[k],records[k]=data,info
    return blobs,records


def pack(root,files,end,attempts):
    outputs=load(root,files)
    graph,peak,audits=bound.strict(outputs,attempts)
    require(peak==end['maximum'] and len(graph)==288 and graph==end['graph'] and
            audits[0]['signs']==end['signs'],'graph and arithmetic')
    if attempts is not None:
        require(attempts==21082 and end['checks']==audits,'R study evidence')
    pairs=pd.DataFrame([dict(a=q['a'],b=q['b'],edge=q['edge'],
                      **{'sign_'+k:q['signs'][i] for i,k in enumerate(export.graph.AXES)},
                      **{r+'_'+k:q[r][i] for r in ROLES for i,k in enumerate(export.graph.AXES)})
                      for q in graph])
    tables=outputs['author']
    derived=export.review(tables,attempts)
    tables=dict(tables,**derived,fronts=pairs)
    require(set(tables)==export.ALL and len(tables)==44,'inventory')
    blobs,records=encode(tables)
    export.verify_files(root,files)
    return blobs,records


def issued(mode,frozen):
    require(mode in FIX,'artificial publication')
    _,log=export.directory(mode,'01')
    begin,end=map(parse_entry,bound.pinned(log,FIX[mode]).splitlines())
    require(begin['event']=='START' and begin['scope']==export.binding(mode,'01') and
            begin['code']==frozen['report'] and begin['study']==export.PIN and
            begin['cap']==LIMIT and begin['inputs']==export.FIX and
            begin['reserve']==(9*1024+256)*MIB and end['event']=='SUCCESS' and begin['calls']==end['calls']==0 and
            end['coordinates']==end['edge_changes']==0 and end['graph']=='AGREE' and
            set(end['files'])==export.ALL,'fixture receipt')
    require(all(set(v)=={'plain_bytes','bytes','plain_sha','sha','rows'}
            and 0<v['plain_bytes']<=export.MAX_RAW and v['bytes']>0 and
            bound.valid(v['sha']) and bound.valid(v['plain_sha']) for v in end['files'].values()),
            'double binding')
    return end


def equivalent(records,end,prior,study_bytes):
    require(records==end['files'] and set(records)==export.ALL,'published bytes')
    require(end['used']==end['charged']+prior<=LIMIT and 0<end['charged'] and
            end['total']==study_bytes+end['used']<=64*MIB,'cumulative budget')
    return dict(sha=digest(packed(records)),rows=sum(r['rows'] for r in records.values()),
                files=len(records),used=end['used'])


def memory(num):
    require(num=='01' and not os.path.lexists(TEST),'unique rehearsal')
    frozen=code()
    emit(TEST,'START',code=frozen,method=digest(packed(frozen)),mode='fixtures',num=num)
    try:
        require(TEMP.resolve()==TEMP and shutil.disk_usage(TEMP).free>(9*1024+256+64)*MIB,
                'fixture location or reserve')
        studies=[]
        for mode in FIX:
            _,_,end=export.study(mode)
            studies.append(end)
        used=total_previous(studies)
        prior=0
        for mode in FIX:
            emit(TEST,'STEP',mode=mode)
            root,files,end=export.study(mode)
            target=issued(mode,frozen)
            blobs,records=pack(root,files,end,None)
            proof=equivalent(records,target,prior,used)
            require(target==issued(mode,frozen) and export.study(mode)==(root,files,end)
                    and frozen==code(),'source drift')
            prior=proof['used']
            emit(TEST,'VERIFIED',mode=mode,record=proof)
            del blobs
        require(used==8568832 and prior==1695744 and TEST.stat().st_size<MIB//2,'prior charges')
    except BaseException as e:
        emit(TEST,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
        raise
    emit(TEST,'SUCCESS',files=132,total=used+prior,written=0)
    print(digest(packed(frozen)),digest(checked_bytes(TEST)),flush=True)


def certificate(pin,frozen):
    rows=list(map(parse_entry,bound.pinned(TEST,pin).splitlines()))
    require([r['event'] for r in rows]==['START']+3*['STEP','VERIFIED']+['SUCCESS'] and
            all(r['calls']==0 for r in rows) and rows[0]['code']==frozen and
            rows[0]['method']==digest(packed(frozen)) and rows[0]['mode']=='fixtures' and
            rows[0]['num']=='01' and rows[-1]['written']==0 and rows[-1]['total']==10264576 and
            rows[-1]['files']==132,'memory validation')
    prior=0
    for mode,s,t in zip(FIX,rows[1::2],rows[2::2]):
        end=issued(mode,frozen)
        require(s['mode']==t['mode']==mode and
                t['record']==equivalent(end['files'],end,prior,8568832),'binding')
        prior=end['used']
    require(prior==1695744,'combined charge')


def approval(raw,method):
    spec=parse_entry(raw)
    require(set(spec)==set('mode trial round N decision calls grant count audit method test'.split())
            and spec['mode']=='R' and spec['trial']=='01' and spec['round']=='S507'
            and type(spec['N']) is int and spec['N']==21082 and type(spec['calls']) is int
            and spec['calls']==0 and spec['decision']=='GO' and spec['method']==method and
            all(bound.valid(spec[k]) for k in ('grant','count','audit','method','test')),'release approval')
    return spec


def study(spec):
    require(spec['mode']=='R','R scope')
    d=bound.grant(bound.pinned(bound.HOME/'act01.json',spec['grant']),METHOD)
    require(d['count']==spec['count'] and d['test']==STUDY_TEST,'study grant')
    _,n=bound.counts(bound.pinned(HERE.parent/'S507_COUNT_01.json',spec['count']),d)
    log=bound.HOME/'study507_R_01.jsonl'
    root=TEMP/'study507_R_01'
    rows=list(map(parse_entry,bound.pinned(log,spec['audit']).splitlines()))
    first,last=rows[0],rows[-1]
    require(n==spec['N'] and first['event']=='START' and first['approval']==d and first['code']==bound.code()
            and first['mode']=='R' and first['num']=='01' and first['pin']==spec['grant'] and
            first['bound']==48*MIB and first['reserve']>=RESERVE and last['event']=='SUCCESS'
            and all(v['calls']==0 for v in rows) and root.resolve()==root,'study scope')
    expected=[(role,key) for role in ROLES for key in ('input',*bound.NAMES,'comparisons')]
    require([(r['role'],r['book']) for r in rows if r['event']=='STEP']==expected,'coverage')
    reports=[r for r in rows if r['event']=='PUBLISHED']
    require([q['role'] for q in reports]==list(ROLES) and len(rows)==len(expected)+4,'publication')
    files={r['role']:r['files'] for r in reports}
    running=MIB
    for q in reports:
        running+=sum(x['charged'] for x in q['files'].values())
        require(running==q['charged'],'table charge')
    require(running==total_previous([last]),'study charge')
    return root,files,last


def run(mode,num,sha):
    require(mode=='R' and num=='01' and bound.valid(sha) and TEMP.resolve()==TEMP,'R release')
    root=export.HOME/STEM
    log=export.HOME/(STEM+'.jsonl')
    require(not os.path.lexists(log) and not os.path.lexists(root),'release reuse')
    frozen=code()
    decision=export.HOME/'release01.json'
    scope=approval(bound.pinned(decision,sha),digest(packed(frozen)))
    emit(log,'START',code=frozen,scope=scope,release=sha,cap=LIMIT,reserve=RESERVE)
    try:
        require(shutil.disk_usage(export.HOME).free>RESERVE+LIMIT,'free space')
        certificate(scope['test'],frozen)
        source=study(scope)
        def enforce(n):
            return release_limit([source[2]],0,n,1)
        blobs,records=pack(*source,scope['N'])
        require(study(scope)==source and code()==frozen,'input changed')
        enforce(65536+sum(len(v)+8192 for v in blobs.values()))
        used=65536
        root.mkdir()
        directory_sync(export.HOME)
        for key,data in blobs.items():
            enforce(used+len(data)+8192)
            require(shutil.disk_usage(root).free>RESERVE+len(data)+8192,'remaining')
            path=root/(key+'.jsonl.gz')
            with path.open('xb') as f:
                require(f.write(data)==len(data),'short report')
                f.flush()
                os.fsync(f.fileno())
            used+=max(path.stat().st_blocks*512,len(data))+4096
            enforce(used)
            require(checked_bytes(path)==data and shutil.disk_usage(root).free>RESERVE,'file')
        directory_sync(root)
        export.verify(root,records)
        export.verify_files(*source[:2])
        terminal=dict(used=used,charged=used,files=records,graph='AGREE',edge_changes=0,
                      coordinates=0,total=enforce(used))
        require(study(scope)==source and code()==frozen and
                approval(bound.pinned(decision,sha),digest(packed(frozen)))==scope and
                max(log.stat().st_size,log.stat().st_blocks*512)+len(packed(terminal))+
                max(4096,root.stat().st_blocks*512)+8192<65536,'drift or service budget')
    except BaseException as e:
        emit(log,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
        raise
    emit(log,'SUCCESS',**terminal)
    print(mode,digest(checked_bytes(log)),sum(v['rows'] for v in records.values()),used,flush=True)


if __name__=='__main__':
    require(__debug__,'assertions')
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    if sys.argv[1:]==['fixtures','01']:
        memory('01')
    else:
        run(*sys.argv[1:])

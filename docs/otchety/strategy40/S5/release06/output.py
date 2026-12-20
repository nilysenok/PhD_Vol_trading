"""One fixed release implementation, with a memory-only rehearsal of three artificial pairs."""
import io
import os
from pathlib import Path
import shutil
import signal
import sys
import pandas as pd
from control05_scores import emit
from strict06 import bound
from report06 import export
from s506.storage import (HERE,TEMP,ROLES,checked_bytes,parse_entry,digest,packed,require,
                          MIB,directory_sync)
from study05.quota import total_previous,release_limit

HOME=HERE/'release06'
TEST=HOME/'memory01.jsonl'
METHOD='a59e73598d6d46826c4e2b7ef4221ae4e8a423332de21add4de0e307472ade6b'
STUDY_TEST='11a0a0069db14ae3902a4cfff92e6ead75622d0d1cfc7575bf858432d56b8797'
FIX=dict(cash='189c022e295594f6cf84831637e511945c502eeb93f445a59a58000209d4e084',
         positive='f7a092d6dafbe8e775671dc15c3ad5fca67b2aca66106b6e379fb0d0186e6ea7',
         matrix='51a170d2fbc97a41aa8d41fdeea9d71a9c0f1f179673515d59c25d710848d78f')
RESERVE=1024*MIB
LIMIT=16*MIB
STEM='published506_R_01'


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


def pack(root,files,end,attempts):
    outputs=load(root,files)
    graph,peak,audits=bound.strict(outputs,attempts)
    require(peak==end['maximum'] and len(graph)==288 and graph==end['graph'] and
            audits[0]['signs']==end['signs'],'graph and arithmetic')
    if attempts is not None:
        require(attempts==20978 and end['checks']==audits,'R study evidence')
    pairs=pd.DataFrame([dict(a=q['a'],b=q['b'],edge=q['edge'],
                      **{'sign_'+k:q['signs'][i] for i,k in enumerate(export.graph.AXES)},
                      **{r+'_'+k:q[r][i] for r in ROLES for i,k in enumerate(export.graph.AXES)})
                      for q in graph])
    tables=outputs['author']
    derived=export.review(tables,attempts)
    tables=dict(tables,**derived,fronts=pairs)
    require(set(tables)==export.ALL and len(tables)==38,'inventory')
    blobs={k:''.join(export.lines(df)).encode() for k,df in sorted(tables.items())}
    require(all(len(raw.splitlines())<=500 for raw in blobs.values()),'line budget')
    records={k:dict(rows=len(tables[k]),bytes=len(blob),sha=digest(blob)) for k,blob in blobs.items()}
    export.verify_files(root,files)
    return blobs,records


def issued(mode,frozen):
    require(mode in FIX,'artificial publication')
    _,log=export.directory(mode,'01')
    begin,end=map(parse_entry,bound.pinned(log,FIX[mode]).splitlines())
    require(begin['event']=='START' and begin['scope']==export.binding(mode,'01') and
            begin['code']==frozen['report'] and begin['study']==export.PIN and
            begin['cap']==LIMIT and end['event']=='SUCCESS' and begin['calls']==end['calls']==0 and
            end['coordinates']==end['edge_changes']==0 and end['graph']=='AGREE' and
            set(end['files'])==export.ALL,'fixture receipt')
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
        require(TEMP.resolve()==TEMP,'fixture location')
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
        require(used==6922240 and prior==7393280,'prior charges')
    except BaseException as e:
        emit(TEST,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
        raise
    emit(TEST,'SUCCESS',files=114,total=used+prior,written=0)
    print(digest(packed(frozen)),digest(checked_bytes(TEST)),flush=True)


def certificate(pin,frozen):
    rows=list(map(parse_entry,bound.pinned(TEST,pin).splitlines()))
    require([r['event'] for r in rows]==['START']+3*['STEP','VERIFIED']+['SUCCESS'] and
            all(r['calls']==0 for r in rows) and rows[0]['code']==frozen and
            rows[0]['method']==digest(packed(frozen)) and rows[0]['mode']=='fixtures' and
            rows[0]['num']=='01' and rows[-1]['written']==0 and rows[-1]['total']==14315520 and
            rows[-1]['files']==114,'memory validation')
    prior=0
    for mode,s,t in zip(FIX,rows[1::2],rows[2::2]):
        end=issued(mode,frozen)
        require(s['mode']==t['mode']==mode and
                t['record']==equivalent(end['files'],end,prior,6922240),'binding')
        prior=end['used']
    require(prior==7393280,'combined charge')


def approval(raw,method):
    spec=parse_entry(raw)
    require(set(spec)==set('mode trial round N decision calls grant count audit method test'.split())
            and spec['mode']=='R' and spec['trial']=='01' and spec['round']=='S506'
            and type(spec['N']) is int and spec['N']==20978 and type(spec['calls']) is int
            and spec['calls']==0 and spec['decision']=='GO' and spec['method']==method and
            all(bound.valid(spec[k]) for k in ('grant','count','audit','method','test')),'release approval')
    return spec


def study(spec):
    require(spec['mode']=='R','R scope')
    d=bound.grant(bound.pinned(bound.HOME/'act01.json',spec['grant']),METHOD)
    require(d['count']==spec['count'] and d['test']==STUDY_TEST,'study grant')
    _,n=bound.counts(bound.pinned(HERE.parent/'S506_COUNT_01.json',spec['count']),d)
    log=bound.HOME/'study506_R_01.jsonl'
    root=TEMP/'study506_R_01'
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
            path=root/(key+'.jsonl')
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
        require(study(scope)==source and code()==frozen and
                approval(bound.pinned(decision,sha),digest(packed(frozen)))==scope and
                log.stat().st_size<16384,'drift')
    except BaseException as e:
        emit(log,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
        raise
    emit(log,'SUCCESS',used=used,charged=used,files=records,graph='AGREE',edge_changes=0,
         coordinates=0,total=enforce(used))
    print(mode,digest(checked_bytes(log)),sum(v['rows'] for v in records.values()),used,flush=True)


if __name__=='__main__':
    require(__debug__,'assertions')
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    if sys.argv[1:]==['fixtures','01']:
        memory('01')
    else:
        run(*sys.argv[1:])

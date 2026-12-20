"""One audit of bounded, already published outputs after external pair acceptance."""
import os
import re
import shutil
import signal
import sys
import time
from pathlib import Path
from study07.source import code,HERE,HOME,fixture,SYNTH,PIN,checked_bytes,parse_entry,digest,TEMP,ROLES
from study07.measure import measure,compare,require
from study07.signs import report
from s507.storage import MIB,packed,directory_sync
from control05_scores import emit

MAXIMUM = 48*MIB
from study07.source import VERSION
from study07.graph import verify as graph
from study05.quota import study_limit, total_previous
from study07.geometry import TABLES as ALL,inventory
TABLES = set(ALL)
inventory()


def write(root,folder,frames,used,reserve):
    require(set(frames)==TABLES,'report inventory '+repr(sorted(set(frames)^TABLES)))
    require(folder.parent==root and root.resolve()==root,'report location')
    folder.mkdir()
    directory_sync(root)
    result = {}
    for key,df in sorted(frames.items()):
        blob = df.to_parquet(index=False,engine='pyarrow',compression='zstd')
        dest = folder/(key+'.parquet')
        required = len(blob)+4096
        require(used+required<MAXIMUM and shutil.disk_usage(root).free>reserve+required,'budget')
        with dest.open('xb') as f:
            require(f.write(blob)==len(blob),'short write')
            f.flush()
            os.fsync(f.fileno())
        directory_sync(folder)
        require(checked_bytes(dest)==blob,'write verification')
        charged = max(dest.stat().st_blocks*512,len(blob))+4096
        used += charged
        require(used<=MAXIMUM and shutil.disk_usage(root).free>reserve,'charged')
        result[key] = dict(rows=len(df),sha256=digest(blob),bytes=len(blob),charged=charged)
    return used,result


def verify_files(root,records):
    require({p.name for p in root.iterdir()}==set(ROLES),'role folders')
    for role,info in records.items():
        folder = root/role
        require(folder.resolve()==folder and set(info)==TABLES and
                {p.name for p in folder.iterdir()}=={k+'.parquet' for k in TABLES},'file inventory')
        for k,r in info.items():
            raw = checked_bytes(folder/(k+'.parquet'))
            require(len(raw)==r['bytes'] and digest(raw)==r['sha256'],'changed '+k)


def version(num):
    require(re.fullmatch('[0-9]{2}',num) and num!='00','audit version')


def journal(mode,num):
    require(mode in SYNTH and num==VERSION[mode],'mode')
    version(num)
    stem = 'study507_'+mode+'_'+num
    return HOME/(stem+'.jsonl'),TEMP/stem


def validate(log,mode,num,before):
    rows = list(map(parse_entry,checked_bytes(log).splitlines()))
    from s507.schema import NAMES
    commands=['input',*NAMES,'comparisons']
    require([(r['role'],r['book']) for r in rows if r['event']=='STEP']==
            [(role,k) for role in ROLES for k in commands],'checkpoint order')
    roles = [q for q in rows if q['event']=='PUBLISHED']
    require(rows[0]['event']=='START' and rows[0]['mode']==mode and rows[0]['code']==before and
            rows[0]['pin']==SYNTH[mode] and rows[0]['num']==num and
            rows[-1]['event']=='SUCCESS' and [r['role'] for r in roles]==list(ROLES) and
            all(r['calls']==0 for r in rows) and set(rows[-1]['maximum'])==TABLES and
            len(rows[-1]['graph'])==288 and all(r['signs']==rows[-1]['signs'] for r in roles) and
            rows[-1]['total']==roles[-1]['charged'] and
            max(rows[-1]['maximum'].values())<=2.e-12,'audit terminal')
    verify_files(journal(mode,num)[1],{r['role']:r['files'] for r in roles})


def prior_usage(mode,num):
    logs=[]
    for other in SYNTH:
        if other==mode:
            break
        log,_=journal(other,VERSION[other])
        validate(log,other,VERSION[other],code())
        logs.append(parse_entry(checked_bytes(log).splitlines()[-1]))
    return total_previous(logs)


def controls(mode):
    # Both hashes first. The comparison itself consumes only the two fields of this mode.
    from study.measure import CTRL
    if mode=='matrix':
        return {}
    pins={k:CTRL[k] for k in ('cash','positive')}
    for k,(tag,pin) in pins.items():
        require(digest(checked_bytes(HERE/('scores05_'+tag+'.jsonl')))==pin,'control signature')
    return {k:v[1] for k,v in pins.items()}


def run(mode,num):
    log,root = journal(mode,num)
    require(TEMP.resolve()==TEMP and not os.path.lexists(log) and not os.path.lexists(root),'new audit')
    start = time.monotonic()
    before = code()
    reserve=(256+9*1024)*MIB
    emit(log,'START',code=before,mode=mode,num=num,pin=SYNTH[mode],bound=MAXIMUM,reserve=reserve)
    try:
        require(before==code(),'source drift')
        require(shutil.disk_usage(TEMP).free>MAXIMUM+reserve,'reserve')
        emit(log,'CONTROLS',pins=controls(mode))
        root.mkdir()
        directory_sync(TEMP)
        prior = prior_usage(mode,num)
        used = study_limit(prior,MIB)
        out,files,proof = {},{},{}
        for role in ROLES:
            def step(book):
                require(code()==before,'permission drift')
                emit(log,'STEP',role=role,book=book)
            step('input')
            source = fixture(mode,role)
            out[role] = measure(role,mode,*source,step)
            proof[role]=report(mode,out[role])
            used,files[role] = write(root,root/role,out[role],used,reserve)
            emit(log,'PUBLISHED',role=role,files=files[role],charged=used,signs=proof[role])
            print(role,len(files[role]),sum(map(len,out[role].values())),used,flush=True)
        require(proof['author']==proof['independent'],'different signs')
        edges=graph(out)
        peak = compare(*out.values())
        verify_files(root,files)
        for role in ROLES:
            fixture(mode,role)
        terminal=dict(signs=proof['author'],graph=edges,maximum=peak,
                      charged=used-prior,total=used,seconds=time.monotonic()-start)
        require(before==code() and log.stat().st_size+len(packed(terminal))*2+4096<MIB
                and shutil.disk_usage(root).free>reserve+MIB,'changed binding or budget')
    except BaseException as e:
        emit(log,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
        raise
    emit(log,'SUCCESS',**terminal)
    print(mode,max(peak.values()),digest(checked_bytes(log)),flush=True)


if __name__=='__main__':
    os.environ['NUMBA_CACHE_DIR'] = str(TEMP/'numba')
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])

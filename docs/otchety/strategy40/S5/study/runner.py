"""One audit of bounded, already published outputs after external pair acceptance."""
import os
import re
import shutil
import signal
import sys
import time
from pathlib import Path
from study.source import code,HERE,HOME,fixture,SYNTH,PIN,checked_bytes,parse_entry,digest,TEMP,ROLES
from study.measure import measure,compare,require
from candidate.livecheck import inspect,compatible,saved
from candidate.storage import MIB,packed,directory_sync
from control05_scores import emit

MAXIMUM = 64*MIB
CHECK = HERE/'candidate/check02.jsonl'
TABLES = set(('slices hours ticker_year dd loss_pairs trades tail clock rights funds opportunity units dividends '
             'scores risk moves differences composition known_market delay support exclusions funnel maxT').split())


def write(root,folder,frames,used,reserve):
    require(set(frames)==TABLES and folder.parent==root and root.resolve()==root,'report inventory')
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


def binding():
    from candidate.check import current
    raw = checked_bytes(CHECK)
    require(digest(raw)==PIN and current()==parse_entry(raw.splitlines()[0])['sources'],'CHECK02')
    return code()


def version(num):
    require(re.fullmatch('[0-9]{2}',num) and num!='00','audit version')


def journal(mode,num):
    require(mode in (*SYNTH,'R'),'mode')
    version(num)
    stem = 'study05_'+mode+'_'+num
    return HOME/(stem+'.jsonl'),TEMP/stem


def validate(log,mode,num,before):
    rows = list(map(parse_entry,checked_bytes(log).splitlines()))
    roles = [q for q in rows if q['event']=='PUBLISHED']
    require(rows[0]['event']=='START' and rows[0]['mode']==mode and rows[0]['code']==before and
            rows[0]['pin']==SYNTH[mode] and rows[0]['num']==num and
            rows[-1]['event']=='SUCCESS' and [r['role'] for r in roles]==list(ROLES) and
            all(r['calls']==0 for r in rows) and set(rows[-1]['maximum'])==TABLES and
            max(rows[-1]['maximum'].values())<=2.e-12,'audit terminal')
    verify_files(journal(mode,num)[1],{r['role']:r['files'] for r in roles})


def grant(num):
    version(num)
    raw = checked_bytes(HOME/('act'+num+'.json'))
    data = parse_entry(raw)
    require(data==dict(round='S501',mode='R',attempt='01',audit=num,approval='GO',calls=0,
            proof=PIN,witness=data['witness'],pair=data['pair'],runs=data['runs']) and
            set(data['runs'])==set(ROLES) and set(data['witness'])=={'num',*SYNTH} and
            all(re.fullmatch('[a-f0-9]{64}',s) for s in
                [data['pair'],*data['runs'].values(),*(data['witness'][k] for k in SYNTH)]),'audit grant')
    return data,digest(raw)


def accepted(data,before):
    from candidate.admission import Grant
    witness = data['witness']
    for mode in SYNTH:
        n = witness['num']
        proof,_ = journal(mode,n)
        require(digest(checked_bytes(proof))==witness[mode],'synthetic gate')
        validate(proof,mode,n,before)
    grants = {role:Grant(role,'01',CHECK) for role in ROLES}
    raw = checked_bytes(TEMP/'S501_pair_01.jsonl')
    require(digest(raw)==data['pair'],'pair digest')
    start,end = map(parse_entry,raw.splitlines())
    require(start['status']=='START' and start['proof']==PIN and
            start['grants']==[g.sha for g in grants.values()] and
            end['status']=='SUCCESS' and start['calls']==end['calls']==0,'pair')
    return grants


def publication(data,grants,role):
    from candidate.admission import receipt
    g = grants[role]
    require(digest(checked_bytes(g.root/'run.jsonl'))==data['runs'][role],'role digest')
    rows = receipt(g)
    base = g.root/role
    views,meta = inspect(base,'R',role,g.evidence(),rows[2:-2])
    require(meta['run_id']==rows[1]['run_id'],'role identity')
    return meta,((compatible(t),v) for t,v in saved(base,role,views))


def run(mode,num):
    log,root = journal(mode,num)
    require(TEMP.resolve()==TEMP and not os.path.lexists(log) and not os.path.lexists(root),'new audit')
    start = time.monotonic()
    before = code()
    real = mode=='R'
    data,pin = grant(num) if real else (None,SYNTH[mode])
    reserve = (1024 if real else 256)*MIB
    emit(log,'START',code=before,mode=mode,num=num,pin=pin,approval=data,bound=MAXIMUM,reserve=reserve)
    try:
        require(before==binding(),'code drift')
        if real:
            grants = accepted(data,before)
        require(shutil.disk_usage(TEMP).free>MAXIMUM+reserve,'reserve')
        root.mkdir()
        directory_sync(TEMP)
        used = MIB
        out,files = {},{}
        for role in ROLES:
            def step(book):
                require(code()==before and (not real or grant(num)==(data,pin)),'permission drift')
                emit(log,'STEP',role=role,book=book)
            step('input')
            source = publication(data,grants,role) if real else fixture(mode,role)
            out[role] = measure(role,mode,*source,step)
            used,files[role] = write(root,root/role,out[role],used,reserve)
            emit(log,'PUBLISHED',role=role,files=files[role],charged=used)
            print(role,len(files[role]),sum(map(len,out[role].values())),used,flush=True)
        peak = compare(*out.values())
        verify_files(root,files)
        if real:
            require(grant(num)==(data,pin),'approval drift')
            for role in ROLES:
                publication(data,accepted(data,before),role)
        else:
            for role in ROLES:
                fixture(mode,role)
        require(before==binding() and log.stat().st_size<MIB//2,'changed binding')
    except BaseException as e:
        emit(log,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
        raise
    emit(log,'SUCCESS',maximum=peak,charged=used,seconds=time.monotonic()-start)
    print(mode,max(peak.values()),digest(checked_bytes(log)),flush=True)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])

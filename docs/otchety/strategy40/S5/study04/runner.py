"""One audit of bounded, already published outputs after external pair acceptance."""
import os
import re
import shutil
import signal
import sys
import time
from pathlib import Path
from study04.source import code,HERE,HOME,fixture,SYNTH,PIN,checked_bytes,parse_entry,digest,TEMP,ROLES
from study04.measure import measure,compare,require
from s504.smoke import inspect,compatible,saved
from s504.storage import MIB,packed,directory_sync
from control05_scores import emit

MAXIMUM = 48*MIB
from study04.source import CHECK
from study04.graph import verify as graph
from study04.quota import study_limit, total_previous
TABLES = set(('slices hours ticker_year dd loss_pairs trades tail clock rights funds opportunity units dividends '
             'scores risk moves differences composition windows shapes states components amplitude attrition intersections season delay support exclusions funnel maxT').split())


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


def binding():
    from s504.check import current
    raw = checked_bytes(CHECK)
    require(digest(raw)==PIN and current()==parse_entry(raw.splitlines()[0])['sources'],'CHECK01')
    return code()


def version(num):
    require(re.fullmatch('[0-9]{2}',num) and num!='00','audit version')


def journal(mode,num):
    require(mode in (*SYNTH,'R'),'mode')
    version(num)
    stem = 'study504_'+mode+'_'+num
    return HOME/(stem+'.jsonl'),TEMP/stem


def validate(log,mode,num,before):
    rows = list(map(parse_entry,checked_bytes(log).splitlines()))
    roles = [q for q in rows if q['event']=='PUBLISHED']
    require(rows[0]['event']=='START' and rows[0]['mode']==mode and rows[0]['code']==before and
            rows[0]['pin']==SYNTH[mode] and rows[0]['num']==num and
            rows[-1]['event']=='SUCCESS' and [r['role'] for r in roles]==list(ROLES) and
            all(r['calls']==0 for r in rows) and set(rows[-1]['maximum'])==TABLES and
            len(rows[-1]['graph'])==288 and
            max(rows[-1]['maximum'].values())<=2.e-12,'audit terminal')
    verify_files(journal(mode,num)[1],{r['role']:r['files'] for r in roles})


def grant(num,sha):
    version(num)
    raw = checked_bytes(HOME/('act'+num+'.json'))
    require(digest(raw)==sha,'approval SHA')
    data = parse_entry(raw)
    require(data==dict(round='S504',mode='R',attempt='01',audit=num,approval='GO',calls=0,
            proof=PIN,witness=data['witness'],pair=data['pair'],runs=data['runs'],
            count=data['count'],grants=data['grants'],pair_grant=data['pair_grant']) and type(data['calls']) is int
            and set(data['runs'])==set(ROLES) and len(set(data['runs'].values()))==2
            and set(data['grants'])==set(ROLES) and len(set(data['grants'].values()))==2
            and set(data['witness'])=={'num',*SYNTH} and
            all(re.fullmatch('[a-f0-9]{64}',s) for s in
                [data['pair'],data['count'],data['pair_grant'],*data['runs'].values(),*data['grants'].values(),
                 *(data['witness'][k] for k in SYNTH)]),'audit grant')
    return data,sha


def accepted(data,before):
    from s504.admission import Grant
    witness = data['witness']
    for mode in SYNTH:
        n = witness['num']
        proof,_ = journal(mode,n)
        require(digest(checked_bytes(proof))==witness[mode],'synthetic gate')
        validate(proof,mode,n,before)
    act = checked_bytes(HERE.parent/'S504_COUNT_01.json')
    require(digest(act)==data['count'],'count SHA')
    count = parse_entry(act)
    require(count['event']=='PASS' and count['current']==dict(S5=9639,S6=11157) and
            count['N']==20796 and type(count['N']) is int,'count')
    pub = [q for q in count['publications'] if q['strategy']=='S5']
    require(len(pub)==2 and {q['role']:q['receipt'] for q in pub}==data['runs'],'receipt pins')
    approval = Grant('pair','01',CHECK)
    require(approval.sha==data['pair_grant'] and approval.row['runs']==data['runs'],'pair grant')
    grants = {role:Grant(role,'01',CHECK) for role in ROLES}
    require({k:g.sha for k,g in grants.items()}==data['grants'],'role grants')
    raw = checked_bytes(approval.root)
    require(digest(raw)==data['pair'],'pair digest')
    start,end = map(parse_entry,raw.splitlines())
    require(start['status']=='START' and start['proof']==PIN and start['pair']==approval.sha and
            start['grants']==[g.sha for g in grants.values()] and
            end['status']=='SUCCESS' and start['calls']==end['calls']==0 and
            all(len(end['result']['roles'][role])==17 for role in ROLES),'pair')
    return grants,count['N']


def prior_usage(mode,num):
    if mode=='R':
        return 0
    logs=[]
    for other in SYNTH:
        if other==mode:
            break
        log,_=journal(other,num)
        logs.append(parse_entry(checked_bytes(log).splitlines()[-1]))
    return total_previous(logs)


def publication(data,grants,role):
    from s504.admission import receipt
    g = grants[role]
    require(digest(checked_bytes(g.root/'run.jsonl'))==data['runs'][role],'role digest')
    rows = receipt(g)
    base = g.root/role
    views,meta = inspect(base,'R',role,g.evidence(),rows[2:-2])
    require(meta['run_id']==rows[1]['run_id'],'role identity')
    return meta,((compatible(t),v) for t,v in saved(base,role,views))


def run(mode,num,sha=None):
    log,root = journal(mode,num)
    require(TEMP.resolve()==TEMP and not os.path.lexists(log) and not os.path.lexists(root),'new audit')
    start = time.monotonic()
    before = code()
    real = mode=='R'
    require(real==(sha is not None),'R needs separate GO')
    data,pin = grant(num,sha) if real else (None,SYNTH[mode])
    reserve = (1024 if real else 256+9*1024)*MIB
    emit(log,'START',code=before,mode=mode,num=num,pin=pin,approval=data,bound=MAXIMUM,reserve=reserve)
    try:
        require(before==binding(),'code drift')
        count=None
        if real:
            grants,count = accepted(data,before)
        require(shutil.disk_usage(TEMP).free>MAXIMUM+reserve,'reserve')
        root.mkdir()
        directory_sync(TEMP)
        prior = prior_usage(mode,num)
        used = study_limit(prior,MIB)
        out,files = {},{}
        for role in ROLES:
            def step(book):
                require(code()==before and (not real or grant(num,sha)==(data,pin)),'permission drift')
                emit(log,'STEP',role=role,book=book)
            step('input')
            source = publication(data,grants,role) if real else fixture(mode,role)
            out[role] = measure(role,mode,*source,step,count)
            used,files[role] = write(root,root/role,out[role],used,reserve)
            emit(log,'PUBLISHED',role=role,files=files[role],charged=used)
            print(role,len(files[role]),sum(map(len,out[role].values())),used,flush=True)
        edges=graph(out)
        peak = compare(*out.values())
        verify_files(root,files)
        if real:
            require(grant(num,sha)==(data,pin),'approval drift')
            for role in ROLES:
                publication(data,accepted(data,before)[0],role)
        else:
            for role in ROLES:
                fixture(mode,role)
        require(before==binding() and log.stat().st_size<MIB//2,'changed binding')
    except BaseException as e:
        emit(log,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
        raise
    emit(log,'SUCCESS',graph=edges,maximum=peak,charged=used-prior,total=used,seconds=time.monotonic()-start)
    print(mode,max(peak.values()),digest(checked_bytes(log)),flush=True)


if __name__=='__main__':
    os.environ['NUMBA_CACHE_DIR'] = str(TEMP/'numba')
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])

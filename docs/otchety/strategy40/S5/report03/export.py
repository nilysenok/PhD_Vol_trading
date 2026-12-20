"""Publish only aggregate tables authenticated in both subject and independent study receipts."""
import io
import json
import math
import os
import re
import shutil
import signal
import sys
import pandas as pd
from s503.storage import TEMP,HERE,checked_bytes,digest,parse_entry,ROLES,require,MIB
from control05_scores import emit
from study03 import graph,strict
from study03.runner import TABLES,verify_files,journal,grant
from study.measure import compare
from report03.cuts import review

HOME = HERE/'report03'
FIX = dict(cash='fe49783a97870c8c133d6d6063e5d4f8deaab932aad6d89e438675ee222034d3',
           positive='13061356409248e34421e566417452b66a3214dde65764092c9af704f3a6e05a',
           matrix='36f2a63591273e7ac9b9c417f88944d4f528795936fc7ec179f2fd2eb638d63e')



def binding(mode,num,sha):
    require(mode in (*FIX,'R') and re.fullmatch('[0-9]{2}',num),'scope')
    if mode in FIX:
        require(sha is None,'synthetic authorization')
        return dict(mode=mode,trial='02',audit=FIX[mode],N=None)
    raw=checked_bytes(HOME/('release'+num+'.json'))
    require(sha==digest(raw),'external report approval')
    item=parse_entry(raw)
    require(item['mode']=='R' and item['trial']=='01' and item['calls']==0 and
            item['round']=='S503' and item['decision']=='GO' and
            item['grant']==grant(item['trial'],item['grant'])[1] and item['N']==20744,'report grant')
    return item


def source(root,log,spec):
    buf = checked_bytes(log)
    require(digest(buf)==spec['audit'],'audit hash')
    rows = list(map(parse_entry,buf.splitlines()))
    require(rows[0]['event']=='START' and rows[0]['mode']==spec['mode'] and rows[0]['code']==strict.code() and
            rows[-1]['event']=='SUCCESS' and all(v['calls']==0 for v in rows),'study')
    if spec['mode']=='R':
        require(rows[0]['pin']==spec['grant'],'study act')
        count = checked_bytes(HERE.parent/'S503_COUNT_01.json')
        current = parse_entry(count)
        require(digest(count)==spec['count'] and current['N']==sum(current['current'].values())==spec['N']
                and current['event']=='PASS','ending count')
    manifests = {r['role']:r['files'] for r in rows if r['event']=='PUBLISHED'}
    require(list(manifests)==list(ROLES),'complete audit')
    verify_files(root,manifests)
    output = []
    for role,manifest in manifests.items():
        tables = {}
        for key in sorted(TABLES):
            raw = checked_bytes(root/role/(key+'.parquet'))
            require(digest(raw)==manifest[key]['sha256'],'table '+key)
            tables[key] = pd.read_parquet(io.BytesIO(raw))
            require(len(tables[key])==manifest[key]['rows'],'length '+key)
        output.append(tables)
    pins={role:manifests[role]['scores']['sha256'] for role in ROLES}
    maximum,actual=graph.review(spec['mode'],output,pins)
    recorded=strict.validate(buf,spec['mode'])
    require(json.loads(json.dumps(actual))==recorded,'order evidence')
    pairs=pd.DataFrame([dict(a=q['target'],b=q['other'],author=q['author']['edge'],
                         independent=q['independent']['edge'],unanimous=q['unanimous'],
                         status=q['status'],**{role+'_'+k:q[role]['diff'][i] for role in ROLES
                                              for i,k in enumerate(graph.AXES)})
                         for q in recorded['pairs']])
    require(maximum==rows[-1]['maximum'],'role differences')
    derived = [review(x,spec['N']) for x in output]
    compare(*derived)
    verify_files(root,manifests)
    return dict(output[0],**derived[0],dominance=pairs)


def lines(frame):
    # Bound lines per table while preserving IEEE binary64 via Python's round-trip spelling.
    def emit(row):
        return json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'
    values = frame.to_dict('split')
    require(frame.columns.is_unique and list(frame.index)==list(range(len(frame))),'table keys')
    yield emit({'columns':values['columns'],'rows':len(frame)})
    for start in range(0,len(frame),16):
        group = [[None if pd.isna(item) else item for item in row] for row in values['data'][start:start+16]]
        yield emit(group)


def run(mode,num,sha=None):
    spec = binding(mode,num,sha)
    real = mode=='R'
    base = HOME if real else TEMP
    stem = 'published503_'+mode+'_'+num
    folder,log = base/stem,base/(stem+'.jsonl')
    require(not os.path.lexists(log) and not os.path.lexists(folder),'reuse')
    def code():
        return {p.name:digest(checked_bytes(p)) for p in HOME.glob('*.py')}
    frozen = code()
    emit(log,'START',code=frozen,scope=spec,approval=sha)
    try:
        witness,root = journal(mode,spec['trial'])
        frames = source(root,witness,spec)
        prior=MIB
        if not real:
            for other in FIX:
                q=TEMP/('published503_'+other+'_'+num+'.jsonl')
                if other!=mode and q.exists():
                    end=parse_entry(checked_bytes(q).splitlines()[-1])
                    require(end['event']=='SUCCESS','incomplete sibling')
                    prior+=end['charged']
        study_bytes=0 if real else strict.prior('cash','02')
        for name in (['R'] if real else FIX):
            path,_=journal(name,spec['trial'])
            data=checked_bytes(path)
            require(digest(data)==(spec['audit'] if real else FIX[name]),'study budget pins')
            if name in ('cash','R'):
                study_bytes+=parse_entry(data.splitlines()[-1])['charged']
        require(study_bytes<=48*MIB,'study reserve')
        used,files=prior,{}
        floor = (1024 if real else 256+3*1024)*MIB
        require(shutil.disk_usage(base).free>floor+16*MIB,'storage')
        folder.mkdir()
        for key,frame in sorted(frames.items()):
            raw = ''.join(lines(frame)).encode()
            require(len(raw.splitlines())<=500,'line budget')
            used += len(raw)+4096
            require(used<16*MIB and shutil.disk_usage(base).free>floor+len(raw),'bound')
            file = folder/(key+'.jsonl')
            with file.open('xb') as f:
                require(f.write(raw)==len(raw),'short report')
                f.flush()
                os.fsync(f.fileno())
            used+=max(0,file.stat().st_blocks*512-len(raw))
            require(used<16*MIB and checked_bytes(file)==raw,'report write')
            files[key] = dict(rows=len(frame),bytes=len(raw),sha=digest(raw))
        require(frozen==code() and binding(mode,num,sha)==spec and spec['audit']==digest(checked_bytes(witness)),
                'report drift')
    except BaseException as e:
        emit(log,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
        raise
    emit(log,'SUCCESS',used=used,charged=used-prior,files=files,
         graph='FRONT_DISAGREEMENT' if mode=='matrix' else 'AGREE')
    print(mode,digest(checked_bytes(log)),used)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])

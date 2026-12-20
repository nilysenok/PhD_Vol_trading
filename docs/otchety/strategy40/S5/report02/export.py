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
from s502.storage import TEMP,HERE,checked_bytes,digest,parse_entry,ROLES,require,MIB
from control05_scores import emit
from study02.runner import TABLES,verify_files,journal,grant
from study.measure import compare
from report02.cuts import review

HOME = HERE/'report02'
FIX = dict(cash='ae49fe41aa66c1862226d6060144220940ea73001f7ef96280abf0483b4298b5',
           positive='b006eae183e01662ea76dc51f6d13e83bfa10e2cc00a0deea3d6f12ddca669b3',
           matrix='70f4bf00c94c43206509f0add385f838b0dc5f36ba6866042677c82ed79ff333')


def binding(mode,num,sha):
    require(mode in (*FIX,'R') and re.fullmatch('[0-9]{2}',num),'scope')
    if mode in FIX:
        require(sha is None,'synthetic authorization')
        return dict(mode=mode,trial='02',audit=FIX[mode],N=None)
    raw=checked_bytes(HOME/('release'+num+'.json'))
    require(sha==digest(raw),'external report approval')
    item=parse_entry(raw)
    require(item['mode']=='R' and item['trial']=='01' and item['calls']==0 and
            item['round']=='S502' and item['decision']=='GO' and
            item['grant']==grant(item['trial'],item['grant'])[1] and item['N']==20672,'report grant')
    return item


def source(root,log,spec):
    buf = checked_bytes(log)
    require(digest(buf)==spec['audit'],'audit hash')
    rows = list(map(parse_entry,buf.splitlines()))
    require(rows[0]['event']=='START' and rows[0]['mode']==spec['mode'] and
            rows[-1]['event']=='SUCCESS' and all(v['calls']==0 for v in rows),'study')
    if spec['mode']=='R':
        require(rows[0]['pin']==spec['grant'],'study act')
        count = checked_bytes(HERE.parent/'S502_COUNT_01.json')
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
    maximum = compare(*output)
    require(maximum==rows[-1]['maximum'],'role differences')
    derived = [review(x,spec['N']) for x in output]
    compare(*derived)
    verify_files(root,manifests)
    return dict(output[0],**derived[0])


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
    stem = 'published502_'+mode+'_'+num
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
                q=TEMP/('published502_'+other+'_'+num+'.jsonl')
                if other!=mode and q.exists():
                    end=parse_entry(checked_bytes(q).splitlines()[-1])
                    require(end['event']=='SUCCESS','incomplete sibling')
                    prior+=end['charged']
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
    emit(log,'SUCCESS',used=used,charged=used-prior,files=files)
    print(mode,digest(checked_bytes(log)),used)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])

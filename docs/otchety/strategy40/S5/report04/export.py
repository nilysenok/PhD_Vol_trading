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
from s504.storage import TEMP,HERE,checked_bytes,digest,parse_entry,ROLES,require,MIB
from control05_scores import emit
from study04 import graph
from study04.source import code as study_code
from study04.quota import release_limit
from study04.runner import TABLES,verify_files,journal,grant
from study.measure import compare
from report04.cuts import review

HOME = HERE/'report04'
FIX=dict(cash='eefec9d29173294faf3cc768f5289320f991e3d48ac2bd4e7a5d4a47275feae9',
         positive='0229fa9338c200bf870d40e749ab2f0a6933b83e4c04efeffdf3491594dfbb7d',
         matrix='26b5cb2015517213599ba3d9245a95980fb7bb431e2f3c90f166e9c6dd7db944')


def binding(mode,num,sha):
    require(mode in (*FIX,'R') and re.fullmatch('[0-9]{2}',num),'scope')
    if mode in FIX:
        require(sha is None,'synthetic authorization')
        return dict(mode=mode,trial='01',audit=FIX[mode],N=None)
    raw=checked_bytes(HOME/('release'+num+'.json'))
    require(sha==digest(raw),'external report approval')
    item=parse_entry(raw)
    require(item['mode']=='R' and item['trial']=='01' and item['calls']==0 and
            item['round']=='S504' and item['decision']=='GO' and
            item['grant']==grant(item['trial'],item['grant'])[1] and item['N']==20796,'report grant')
    return item


def source(root,log,spec):
    buf = checked_bytes(log)
    require(digest(buf)==spec['audit'],'audit hash')
    rows = list(map(parse_entry,buf.splitlines()))
    require(rows[0]['event']=='START' and rows[0]['mode']==spec['mode'] and rows[0]['code']==study_code() and
            rows[-1]['event']=='SUCCESS' and all(v['calls']==0 for v in rows),'study')
    if spec['mode']=='R':
        require(rows[0]['pin']==spec['grant'],'study act')
        count = checked_bytes(HERE.parent/'S504_COUNT_01.json')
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
    recorded=graph.verify(dict(zip(ROLES,output)))
    require(recorded==rows[-1]['graph'] and len(recorded)==288,'graph evidence')
    pairs=pd.DataFrame([dict(a=q['a'],b=q['b'],edge=q['edge'],
                          **{'sign_'+k:q['signs'][i] for i,k in enumerate(graph.AXES)},
                          **{role+'_'+k:q[role][i] for role in ROLES
                                              for i,k in enumerate(graph.AXES)})
                         for q in recorded])
    maximum=compare(*output)
    require(maximum==rows[-1]['maximum'],'role differences')
    derived = [review(x,spec['N']) for x in output]
    compare(*derived)
    verify_files(root,manifests)
    tables=dict(output[0],**derived[0],dominance=pairs)
    require(len(tables)==35,'aggregate inventory')
    return tables


def lines(frame):
    # Bound lines per table while preserving IEEE binary64 via Python's round-trip spelling.
    def emit(row):
        return json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'
    values = frame.to_dict('split')
    require(frame.columns.is_unique and list(frame.index)==list(range(len(frame))),'table keys')
    yield emit({'columns':values['columns'],'rows':len(frame)})
    stride=max(16,(len(frame)+498)//499)
    for start in range(0,len(frame),stride):
        group = [[None if pd.isna(item) else item for item in row] for row in values['data'][start:start+stride]]
        yield emit(group)


def run(mode,num,sha=None):
    spec = binding(mode,num,sha)
    real = mode=='R'
    base = HOME if real else TEMP
    stem = 'published504_'+mode+'_'+num
    folder,log = base/stem,base/(stem+'.jsonl')
    require(not os.path.lexists(log) and not os.path.lexists(folder),'reuse')
    def code():
        return {p.name:digest(checked_bytes(p)) for p in HOME.glob('*.py')}
    frozen = code()
    emit(log,'START',code=frozen,scope=spec,approval=sha)
    try:
        witness,root = journal(mode,spec['trial'])
        frames = source(root,witness,spec)
        prior=0
        if not real:
            for other in FIX:
                q=TEMP/('published504_'+other+'_'+num+'.jsonl')
                if other==mode:
                    break
                record=list(map(parse_entry,checked_bytes(q).splitlines()))
                end=record[-1]
                require(record[0]['scope']==binding(other,num,None) and end['event']=='SUCCESS' and
                        end['charged']>0 and end['used']==prior+end['charged'],'incomplete sibling')
                prior=end['used']
        studies=[]
        for name in (['R'] if real else FIX):
            path,_=journal(name,spec['trial'])
            data=checked_bytes(path)
            require(digest(data)==(spec['audit'] if real else FIX[name]),'study budget pins')
            studies.append(parse_entry(data.splitlines()[-1]))
        def enforce(n):
            return release_limit(studies,prior,n,1 if real else 3)
        enforce(65536)
        used,files=prior+65536,{}
        floor = (1024 if real else 256+9*1024)*MIB
        require(shutil.disk_usage(base).free>floor+16*MIB,'storage')
        folder.mkdir()
        for key,frame in sorted(frames.items()):
            raw = ''.join(lines(frame)).encode()
            require(len(raw.splitlines())<=500,'line budget')
            used += len(raw)+4096
            enforce(used-prior)
            require(used<16*MIB and shutil.disk_usage(base).free>floor+len(raw),'bound')
            file = folder/(key+'.jsonl')
            with file.open('xb') as f:
                require(f.write(raw)==len(raw),'short report')
                f.flush()
                os.fsync(f.fileno())
            used+=max(0,file.stat().st_blocks*512-len(raw))
            enforce(used-prior)
            require(used<16*MIB and checked_bytes(file)==raw,'report write')
            files[key] = dict(rows=len(frame),bytes=len(raw),sha=digest(raw))
        require(frozen==code() and binding(mode,num,sha)==spec and spec['audit']==digest(checked_bytes(witness)),
                'report drift')
    except BaseException as e:
        emit(log,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
        raise
    emit(log,'SUCCESS',used=used,charged=used-prior,files=files,
         graph='AGREE',total=enforce(used-prior))
    print(mode,digest(checked_bytes(log)),used)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])

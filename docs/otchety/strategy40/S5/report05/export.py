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
from s505.storage import TEMP,HERE,checked_bytes,digest,parse_entry,ROLES,require,MIB
from control05_scores import emit
from study05 import graph
from study05.source import code as study_code
from study05.quota import release_limit
from study05.runner import TABLES,verify_files,journal,grant
from study.measure import compare
from report05.cuts import review
from strict05 import bound as bridge
from strict05 import recheck

HOME = HERE/'report05'
FIX=dict(cash='260607d262f6a623bb603d8a25c8e3420de143aaccf1c5fc13d4dfb2e92462c8',
         positive='07cd9e28cc6de314eef393711a963703ff6d57326acb2467334565e590e867e3',matrix='562de7b532ccb72e2d17aab8e33af150561aa15e97ace264fadd977d312bd49d')


def binding(mode,num,sha):
    require(mode in (*FIX,'R') and re.fullmatch('[0-9]{2}',num),'scope')
    if mode in FIX:
        require(sha is None,'synthetic authorization')
        return dict(mode=mode,trial='01',audit=FIX[mode],N=None,
                    supplement=bridge.MATRIX if mode=='matrix' else None)
    raw=checked_bytes(HOME/('release'+num+'.json'))
    require(sha==digest(raw),'external report approval')
    item=parse_entry(raw)
    require(item['mode']=='R' and item['trial']=='01' and item['calls']==0 and
            item['round']=='S505' and item['decision']=='GO' and
            item['grant']==grant(item['trial'],item['grant'])[1] and item['N']==20888,'report grant')
    return item


def source(root,log,spec):
    buf = checked_bytes(log)
    require(digest(buf)==spec['audit'],'audit hash')
    rows = list(map(parse_entry,buf.splitlines()))
    matrix=spec['mode']=='matrix'
    code=bridge.code() if spec['mode']=='R' else study_code()
    require(rows[0]['event']=='START' and rows[0]['mode']==spec['mode'] and rows[0]['code']==code and
            rows[-1]['event']==('ERROR' if matrix else 'SUCCESS') and all(v['calls']==0 for v in rows),'study')
    if matrix:
        require(spec['supplement']==bridge.MATRIX and spec['audit']==recheck.OLD['matrix'],'test matrix')
        expected,end=bridge.supplement(rows)
    else:
        end=rows[-1]
    if spec['mode']=='R':
        require(rows[0]['pin']==spec['grant'],'study act')
        count = checked_bytes(HERE.parent/'S505_COUNT_01.json')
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
    if matrix:
        recorded=recheck.relations({r:f['scores'] for r,f in zip(ROLES,output)},
                 {r:manifests[r]['scores']['sha256'] for r in ROLES})
        require(recorded==expected,'recorded diagnostic')
    else:
        strict=graph.verify(dict(zip(ROLES,output)))
        require(strict==end['graph'] and len(strict)==288,'graph evidence')
        recorded=[dict(a=q['a'],b=q['b'],axes=[],changed=False,
                 **{r:dict(edge=q['edge'],signs=q['signs'],diff=q[r]) for r in ROLES}) for q in strict]
    pairs=pd.DataFrame([dict(a=q['a'],b=q['b'],edge=q['author']['edge'],
                         changed=q['changed'],axes=','.join(q['axes']),
                         **{r+'_edge':q[r]['edge'] for r in ROLES},
                         **{r+'_sign_'+k:q[r]['signs'][i] for r in ROLES for i,k in enumerate(graph.AXES)},
                         **{r+'_'+k:q[r]['diff'][i] for r in ROLES for i,k in enumerate(graph.AXES)})
                         for q in recorded])
    require(len(pairs)==288 and not pairs.changed.any() and
            sum(pairs['axes']!='')==(4 if matrix else 0),'decision proof')
    maximum=compare(*output)
    require(maximum==end['maximum'],'role differences')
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
    stem = 'published505_'+mode+'_'+num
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
                q=TEMP/('published505_'+other+'_'+num+'.jsonl')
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
            record=parse_entry(data.splitlines()[-1])
            if name=='matrix':
                _,end=bridge.supplement(list(map(parse_entry,data.splitlines())))
                require(end['spent']==recheck.COST,'prior charges')
                record=dict(event='SUCCESS',calls=0,total=end['spent'],charged=end['spent']-studies[-1]['total'])
            studies.append(record)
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
         graph=recheck.FLAGS if mode=='matrix' else 'AGREE',edge_changes=0,
         coordinates=4 if mode=='matrix' else 0,total=enforce(used-prior))
    print(mode,digest(checked_bytes(log)),used)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])

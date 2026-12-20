"""One supplementary review of already published artificial outputs. No trading callback."""
import io
import os
from pathlib import Path
import shutil

import pandas as pd
from audit05 import matrix_front as diag
from control05_scores import emit
from study05 import graph,runner
from study05.source import HOME,ROLES,TEMP,SYNTH,checked_bytes,digest,require,parse_entry
from s505.storage import MIB,packed

FOLDER=Path(__file__).resolve().parent
OLD=dict(cash='260607d262f6a623bb603d8a25c8e3420de143aaccf1c5fc13d4dfb2e92462c8',
         positive='07cd9e28cc6de314eef393711a963703ff6d57326acb2467334565e590e867e3',
         matrix='562de7b532ccb72e2d17aab8e33af150561aa15e97ace264fadd977d312bd49d')
EVIDENCE='cc885b71bf767bc39422514a65400361a86765394283609728642f22e0d8d40a'
FLAGS='COORDINATE_DISAGREEMENT'
OUT=FOLDER/'matrix02.jsonl'
RESERVE=256*MIB+9*1024*MIB
COST=6979584+MIB
EXPECTED={('A','B'):('1/70368744177664','0'),('E_A','E_B'):('1/70368744177664','-1/140737488355328'),
          ('B','A'):('-1/70368744177664','0'),('E_B','E_A'):('-1/70368744177664','1/140737488355328')}


def read(path,sha):
    raw=checked_bytes(path)
    require(digest(raw)==sha,'evidence binding')
    return list(map(parse_entry,raw.splitlines()))


def code():
    return {p.name:digest(checked_bytes(p)) for p in (FOLDER/'METHOD.md',FOLDER/'recheck.py',
                FOLDER/'test_recheck_s505.py',Path(diag.__file__))}


def proof(mode,fields,pairs,expected,rawpins):
    require(mode=='matrix' and rawpins==diag.PINS,'only the synthetic matrix')
    require(fields==expected[0] and pairs==expected[1] and len(pairs)==288 and len(fields)==175,
            'exact diagnostic')
    seen={}
    for q in pairs:
        left,right=q['author'],q['independent']
        require(not q['changed'] and left['edge']==right['edge'],'edge drift')
        if left['signs']!=right['signs']:
            require(q['axes']==['annual'],'unexpected coordinate')
            seen[q['a'],q['b']]=(left['diff'][1],right['diff'][1])
    require(seen==EXPECTED,'unexpected disagreements')


def evidence():
    rows=read(FOLDER.parent/'audit05/front01.jsonl',EVIDENCE)
    require(rows[0]['event']=='START' and rows[0]['source']==code()['matrix_front.py']
            and rows[0]['sha']==OLD['matrix'] and rows[0]['scores']==diag.PINS and
            rows[-1]['event']=='SUCCESS' and all(q['calls']==0 for q in rows),'diagnostic')
    return ([v for q in rows for v in q.get('changes',[])],[v for q in rows for v in q.get('items',[])])


def relations(scores,pins):
    require(list(scores)==list(ROLES),'role order')
    fields,pairs=diag.compare(*(v.set_index('book') for v in scores.values()))
    proof('matrix',fields,pairs,evidence(),pins)
    truth={k:graph.own(v) for k,v in scores.items()}
    for q in pairs:
        key=q['a'],q['b']
        for who,(table,_) in truth.items():
            z=table[key]
            require(q[who]==dict(signs=z['sign'],diff=z['diff'],edge=z['edge']),'two exact evaluations')
    return pairs


def check():
    prior=0
    for mode,pin in OLD.items():
        log,root=runner.journal(mode,'01')
        rows=read(log,pin)
        require(len(rows)==60 and rows[0]['event']=='START' and rows[0]['mode']==mode and
                rows[0]['code']==runner.binding() and rows[0]['pin']==SYNTH[mode] and
                all(q['calls']==0 for q in rows),'original audit')
        pub=[q for q in rows if q['event']=='PUBLISHED']
        require([q['role'] for q in pub]==list(ROLES),'roles')
        prior+=MIB
        for role,info in zip(ROLES,pub):
            require([q['book'] for q in rows if q['event']=='STEP' and q['role']==role]==
                    ['input',*diag.BOOKS,'comparisons'],'progression')
            prior+=sum(x['charged'] for x in info['files'].values())
            require(prior==info['charged'],'storage')
        if mode!='matrix':
            require(rows[-1]['event']=='SUCCESS' and rows[-1]['total']==prior,'other audit')
    require(rows[-1]['event']=='ERROR' and rows[-1]['reason']=='''ValueError("coordinate order ('A', 'B')")'''
            and prior+MIB==COST<=48*MIB,'original stop')
    records={p['role']:p['files'] for p in pub}
    runner.verify_files(root,records)
    pins={r:v['scores']['sha256'] for r,v in records.items()}
    require(pins==diag.PINS,'score pins')
    outputs={}
    for role,files in records.items():
        tables={}
        for name,f in files.items():
            blob=checked_bytes(root/role/(name+'.parquet'))
            require(len(blob)==f['bytes'] and digest(blob)==f['sha256'],'table bytes')
            tables[name]=pd.read_parquet(io.BytesIO(blob))
            require(len(tables[name])==f['rows'],'table length')
        outputs[role]=tables
    pairs=relations({k:v['scores'] for k,v in outputs.items()},pins)
    delta=runner.compare(*outputs.values())
    require(set(delta)==runner.TABLES and max(delta.values())<=2e-12,'comparison inventory')
    runner.verify_files(root,records)
    require(read(log,OLD['matrix'])==rows,'matrix drift')
    return records,pairs,delta


def run():
    require(not os.path.lexists(OUT) and shutil.disk_usage(TEMP).free>RESERVE+48*MIB,'quota')
    before=code()
    emit(OUT,'START',code=before,original=OLD,diagnosis=EVIDENCE,mode='matrix',version='02')
    try:
        values=check()
        files,pairs,delta=values
        require(values==check() and before==code(),'two readings')
        emit(OUT,'BOUND',files=files)
        for i in range(0,len(pairs),16):
            emit(OUT,'RELATIONS',rows=pairs[i:i+16])
        require(OUT.stat().st_size<MIB//2 and shutil.disk_usage(TEMP).free>RESERVE,'charge')
    except BaseException as e:
        emit(OUT,'ERROR',reason=repr(e)[:800])
        raise
    emit(OUT,'SUCCESS',status=FLAGS,coordinates=4,edge_changes=0,maximum=delta,spent=COST,
         graph=digest(packed(pairs)))
    print(digest(checked_bytes(OUT)),max(delta.values()))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    run()

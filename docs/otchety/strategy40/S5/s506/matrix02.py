"""One fixed artificial matrix with two fresh input oracles, sealed scores and disk traces."""
import os
import shutil
import signal
import sys
from pathlib import Path

from s506 import smoke
from s506.budget02 import Books02, ROOT, CAP, RESERVE, Meter, FIELDS
from s506.budget02 import admission, allowance, check_version, replay
from s506.storage import checked_bytes, parse_entry, packed, digest, require, MIB, TEMP, ROLES
from r05_replay import emit,sha

HERE=Path(__file__).resolve().parent
OLD=TEMP/'candidate506_matrix_01'/'wave.jsonl'
ACT=HERE.parents[1]/'S5_BUDGET06_02.md'
BASE='7bd70d9da1df072d807ee3e22a6fdfbf27d2ce76'
WAVE='0752c86acf9260bf01f51f7f5641350f53a2b0c05e58b096a91f37b2aafec783'
PREFIX='f8004f7923816a08f7122d0d80a9de4e3a8415fe3b309154120bd643757b6e73'
BUDGET='e18873705b7e97e93b93094bbafe9bc17c9b1be167d1bb411b3cc0ba67e2a4a2'
CODE='a7b66b18e2e515d2d734ad4f2b36363766bc491dc6cc1089279997b9da8177f4'


def method():
    require(sha(HERE/'storage.py')=='240836687711cce35d6c7f9e4c707446135d7e54a8919bd78ea79b57a9ac4848'
            and sha(HERE/'smoke.py')=='537d75372cfec9a4c29155614af18f43ffefa98d7be873441d840cd46906c5dc'
            and sha(ACT)==BUDGET,'unsigned source')
    check_version()
    require(digest(packed(smoke.freeze()))==CODE,'changed calculation')
    extra={k:sha(HERE/k) for k in ('budget02.py','matrix02.py','test_budget02_s506.py','MATRIX02.md')}
    return dict(base=BASE,sources=CODE,act=BUDGET,previous=WAVE,prefix=PREFIX,modules=extra)


def history():
    data=checked_bytes(OLD)
    prefix=checked_bytes(HERE/'prefix01.jsonl')
    require(digest(data)==WAVE and digest(prefix)==PREFIX,'damaged previous attempt')
    rows=[parse_entry(r) for r in data.splitlines()]
    aux=[parse_entry(r) for r in prefix.splitlines()]
    ids={r['start']['attempt_id'] for r in rows if r['status']=='CALL'}
    require(len(ids)==51 and digest(packed(rows[0]['sources']))==CODE and
            rows[-1]['status']=='ERROR' and aux[0]['wave']==WAVE and
            aux[-1]['event']=='VERIFIED' and aux[-1]['starts']==51,'unlinked prefix')
    return ids


def perform(role,source,binding,events):
    log=ROOT/'wave.jsonl'
    root=ROOT/role
    oracle=ROOT/'generated'/role
    emit(log,'SETUP',role=role)
    proof=dict(pins=smoke.generate(oracle.parent,role,'matrix'),method=CODE)
    size=smoke.bytes_used(oracle)
    limit=allowance(size)
    pending=CAP if role=='author' else 0
    events.update(oracle=size,limit=limit,pending=pending,reserve=RESERVE)
    emit(log,'OPEN',role=role,proof=proof)
    root.mkdir()
    admission(root,role,limit,RESERVE,pending,size)
    meter=Meter(root,limit,pending,events['records'])
    def gate():
        require(ROOT.resolve()==ROOT and ROOT.parent==TEMP and oracle.resolve()==oracle and
                root.resolve()==root and root.parent==ROOT and root.name==role,'scope')
        require(meter.limit==limit and meter.reserve==RESERVE and meter.pending==pending,'cap drift')
    gate()
    session=Books02(meter,role,'matrix',proof)
    try:
        emit(log,'BOOT',role=role,run_id=session.uid,boot=sha(session.boot))
        timers=smoke.dispatch(session,(oracle/'M10',oracle/'1734',oracle/'C118'),proof,gate,log)
        gate()
        files=smoke.inventory(root)
        meter.check()
        events['sha256']=digest(packed(events['records']))
        facts=replay(events,True)
        require(facts['observed']==meter.observed and events['records'][-1][5:7]==
                [meter.estimate,meter.logical] and meter.charged+size+8*MIB<=CAP and
                smoke.bytes_used(oracle)==size and method()==binding and source==smoke.freeze(),
                'published budget or sources')
        emit(log,'PUBLISHED',role=role,files=files,proof=proof,timers=timers,measure=events,
             charged=meter.charged,logical=meter.logical,observed=meter.observed,
             estimate=meter.estimate,meter_summary=facts)
    except BaseException as exc:
        if not session.closed:
            session.aborted(exc)
        raise


def traces(source,binding):
    raw=checked_bytes(ROOT/'wave.jsonl')
    rows=list(map(parse_entry,raw.splitlines()))
    require(len(raw)<8*MIB and rows[0]['matrix02']==binding and rows[0]['sources']==source and
            rows[0]['cap']==CAP and rows[0]['reserve']==RESERVE and rows[0]['calls_R']==0,'protocol')
    old=history()
    ids=[r['start']['attempt_id'] for r in rows if r['status']=='CALL']
    require(len(ids)==len(set(ids))==52 and not set(ids)&old,'artificial identities')
    done=[r for r in rows if r['status']=='PUBLISHED']
    require([r['role'] for r in done]==list(ROLES),'role order')
    for role,r in zip(ROLES,done):
        m=r['measure']
        size=smoke.bytes_used(ROOT/'generated'/role)
        admission(ROOT/role,role,m['limit'],m['reserve'],m['pending'],size)
        facts=replay(m,True)
        require(m['oracle']==size and facts==r['meter_summary'] and facts['observed']==r['observed']
                and m['records'][-1][5:7]==[r['estimate'],r['logical']]
                and max(r['observed'],r['estimate'])==r['charged']<=m['limit'],'role statement')
    return rows


def run():
    require(ROOT.parent==TEMP.resolve() and not os.path.lexists(ROOT),'one attempt')
    source=smoke.freeze()
    binding=method()
    require(shutil.disk_usage(TEMP).free>2*CAP+RESERVE,'disk reserve')
    ROOT.mkdir()
    log=ROOT/'wave.jsonl'
    emit(log,'START',mode='matrix',name=ROOT.name,sources=source,calls_R=0,cap=CAP,
         reserve=RESERVE,matrix02=binding)
    current=None
    try:
        history()
        for role in ROLES:
            current=dict(role=role,fields=list(FIELDS),records=[])
            require(shutil.disk_usage(ROOT).free>RESERVE+(2 if role=='author' else 1)*CAP,'role reserve')
            perform(role,source,binding,current)
            current=None
        traces(source,binding)
        result=smoke.review(ROOT,'matrix',source)
        require(method()==binding and smoke.freeze()==source,'method drift')
    except BaseException as exc:
        if current is not None:
            current['sha256']=digest(packed(current['records']))
        emit(log,'INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'ERROR',
             reason=repr(exc),measure=current)
        raise
    emit(log,'SUCCESS',result=result)
    print(sha(log),result['maximum'])


def verify():
    source=smoke.freeze()
    binding=method()
    rows=traces(source,binding)
    require(rows[-1]['status']=='SUCCESS' and
            packed(rows[-1]['result'])==packed(smoke.review(ROOT,'matrix',source))
            and method()==binding and source==smoke.freeze(),'verification')
    print(sha(ROOT/'wave.jsonl'))


if __name__=='__main__':
    os.environ['NUMBA_CACHE_DIR']=str(TEMP/'numba')
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    require(sys.argv[1:] in (['run'],['verify']),'only matrix 02')
    (run if sys.argv[1]=='run' else verify)()

"""Внешняя проверка С5-07. Только три опубликованные искусственные пары, без R."""
from datetime import datetime, timezone
from fractions import Fraction as Q
from io import BytesIO
import json
import os
import re
import sys
import pandas as pd
import pyarrow.parquet as pq

from audit_c131 import HERE, demand, lines, read
from audit_s504 import BASE, ROLES, digest
from audit_s506_matrix import signature
from test_s507_witness import Levels, decide, levels, panel


PINS = dict(cash='35e3ba135b469ed530c3384fcfc29e6dd8723f4e214541facba1898f9ffbe5ad',
            positive='edbc9ecee086dfe10b3dd0ced740b1e574834ff956a723f9008bcf69d03a81c1',
            matrix='f00b9cc1c996da4c439403ee0dc9e115c6ce20b17a6d42ce74d03a25a8b12349')
METHOD='66cd6e7614460074300972920de99ae693b36c89a9c5a913777a590abec88859'
TICKERS='AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
ARMS='Q A B C AJ BY AR BR CR A2 B2 C2'.split()
ORDER=['REF118','E_REF',*ARMS,*['E_'+v for v in ARMS]]
MIB=2**20
RESERVE=9472*MIB
ORIGIN=HERE/'S5/s507'
LOG=HERE/'s507_01.jsonl'


def meter(row,mode,cap):
    m=row['measure']
    seq=m['records']
    demand(m['mode']==mode and m['role']==row['role'] and m['reserve']==RESERVE
           and m['pending']==(cap if row['role']=='author' else 0),'scope')
    demand(m['limit']==cap-m['oracle']-8*MIB and 0<m['oracle']<cap-24*MIB,'oracle')
    demand(signature(seq)==m['sha256'] and len(seq)==1333 and m['fields']==
           'ns phase free fall observed estimate logical remaining charge physical cause'.split(),'samples')
    observed,prev,at=0,seq[0][2],-1
    for j,(ns,phase,free,fall,running,est,logical,hold,write,physical,status) in enumerate(seq):
        observed+=max(0,prev-free)
        demand(at<=ns and min(free,est,logical,hold,write,physical)>=0 and
               observed==running and fall==max(0,prev-free),'measurement')
        if j==0:
            demand([phase,write,physical,status]==['INITIAL',0,0,'OBSERVE'],'initial')
        else:
            buffer=hold+262144+2*16384
            demand(phase=='CHECK' and status=='PASS' and max(est,observed)+write+buffer<=m['limit']
                   and free>=RESERVE+m['pending']+buffer+physical,'limit')
        at,prev=ns,free
    demand([row[k] for k in ('observed','estimate','logical','charged')]==
           [observed,est,logical,max(observed,est)],'charges')
    demand(row['meter_summary']==dict(count=len(seq),observed=observed,stops=[],
           minimum=min(t[2] for t in seq),maximum_drop=max(t[3] for t in seq)),'summary')
    return row['charged']


def registry(base,stream,seen):
    demand([r['status'] for r in stream]==['SETUP','OPEN','BOOT']+['CALL']*26+['PUBLISHED']
           and all(r['role']==base.name for r in stream),'sequence')
    demand(stream[1]['proof']==stream[-1]['proof'] and stream[1]['proof']['method']==METHOD,'binding')
    inv=stream[-1]['files']
    paths=list(base.rglob('*'))
    demand(not any(p.is_symlink() for p in paths) and len(inv)==348
           and sum(name.endswith('.parquet') for name in inv)==288
           and set(inv)=={p.relative_to(base).as_posix() for p in paths if p.is_file()},'inventory')
    for key,pin in inv.items():
        read(base/key,pin)
    def get(name):
        return read(base/name,inv[name])
    boot=get('boot.jsonl')
    demand(digest(boot.splitlines(keepends=True)[0])==stream[2]['boot']
           and [v['status'] for v in lines(boot)]==['START','SUCCESS'],'boot')
    life=lines(get('selected/lifecycle.jsonl'))
    demand([r['status'] for r in life]==['RUN_START']+['START','SUCCESS']*26+['RUN_SUCCESS']
           and all(x['run_id']==stream[2]['run_id'] for x in life),'lifecycle')
    csv=get('attempts.csv').splitlines(keepends=True)
    demand(len(csv)==27,'CSV')
    books={}
    for i,book in enumerate(ORDER):
        call=stream[3+i]
        start,end=life[1+2*i:3+2*i]
        uid=start['attempt_id']
        demand(start==call['start'] and start['name']==end['name']=='S5-07:'+book
               and call['csv']==digest(b''.join(csv[:i+2])),'order')
        demand(re.fullmatch('[a-f0-9]{32}',uid) and uid not in seen and end['attempt_id']==uid,'ID')
        seen.add(uid)
        books[book]='selected/id_'+start['name'].encode().hex()+'_'+uid+'/'
        demand(lines(get(books[book]+'START.json'))==[start]
               and inv[books[book]+'manifest.json']==end['manifest_sha256'],'identity')
    def table(book,kind):
        buf=get(books[book]+'primary/'+kind+'.parquet')
        return pq.ParquetFile(BytesIO(buf)).read(use_threads=False).to_pandas(use_threads=False)
    return table


def expected_matrix():
    """The original independent paper examples predate the implementation."""
    days,tape,selected=panel()
    lookup={}
    for d,i in selected:
        own=tape[i]
        h=levels(d,days,own,True)
        choices,_=decide(h,[own[d][t][3] for t in range(1,7)])
        lookup[str(d),TICKERS[i]]=[k for k in ARMS if choices[k]]
    demand(len(lookup)==1428 and all(lookup.values()) and sum(map(len,lookup.values()))==7014,'matrix')
    return lookup


def flags(raw):
    past,own,prior,counts,windows,prefix,zero,t,op,pre,cs,mask,lev,events,old,recorded=json.loads(raw)
    if mask & 2047:
        demand(not recorded and not lev,'incomplete premise')
        return []
    demand(past==own and len(past)==2 and counts==[47,47] and prefix==63 and
           0<=t<=36000000000 and len(cs)==6,'available observations')
    e,f=prior
    w,m,wr,mr=[r for dates,core,r in windows]
    pivot=lambda a:sum(map(Q,a[:3]))/3
    h=Levels(Q(e[0]),Q(e[2]),max(Q(e[0]),Q(f[0])),Q(w[0]),pivot(w),Q(m[0]),
             Q(wr[0]),pivot(wr),Q(mr[0]),len(windows[0][0]),len(windows[1][0]))
    demand([h.U,h.W,h.T,h.M,h.Wr,h.Tr,h.Mr,h.J,h.P]==list(map(Q,lev)),'thresholds')
    answers,_=decide(h,list(map(Q,cs)),Q(op[1]))
    want=[k for k in ARMS if answers[k]]
    demand(want==recorded,'event')
    return [] if mask else want


def requests(frame,night):
    g=frame[frame.night==night]
    demand(g.kind.eq('NIGHT' if night else 'DAY').all(),'order kind')
    if not len(g):
        return []
    day=g.known.dt.normalize()
    if not night:
        for name,offset in [('known',660),('target',670),('expires',670),('due',1040)]:
            demand((g[name]==day+pd.Timedelta(minutes=offset)).all(),name)
    return sorted(zip(day.dt.strftime('%Y-%m-%d'),g.ticker))


def signals(table,timers,mode,matrix):
    f=table('E_REF','context')
    dates=pd.bdate_range('2015-01-01','2021-12-30').strftime('%Y-%m-%d')
    keys=list(zip(f.date,f.ticker))
    demand(keys==[(d,p) for d in dates for p in TICKERS] and len(keys)==31042,'calendar')
    active={key:signal for key,raw in zip(keys,f.facts) if (signal:=flags(raw))}
    if mode=='matrix':
        demand(active==matrix,'paper keys')
    night=requests(table('E_REF','requests'),True)
    result={}
    for k in ARMS:
        decisions=table(k,'opportunity')
        want=[k in active.get(key,()) for key in keys]
        demand(list(zip(decisions.date,decisions.ticker))==keys and decisions.permission.tolist()==want,
               'mask '+k)
        orders=[key for key,ok in zip(keys,want) if ok]
        single,combined=table(k,'requests'),table('E_'+k,'requests')
        demand(requests(single,False)==requests(combined,False)==orders and not requests(single,True)
               and requests(combined,True)==night,'orders '+k)
        result[k]=len(orders)
    demand((len(active),sum(result.values()))==dict(cash=(0,0),positive=(68,612),matrix=(1428,7014))[mode]
           and timers['dates']==31042 and timers['empty']==31042-len(active) and timers['tables']==12
           and timers['requests']==sum(result.values()),'timers')
    return dict(order_count=result,keys=len(active),night=len(night),signals=signature(
        [[*k,v] for k,v in sorted(active.items())]))


def audit(log):
    matrix=expected_matrix()
    prior,seen={},set()
    for mode,pin in PINS.items():
        folder=BASE/('candidate507_'+mode+'_01')
        wave=lines(read(folder/'wave.jsonl',pin))
        start=wave[0]
        cap=(512 if mode=='matrix' else 256)*MIB
        demand(len(wave)==62 and start['status']=='START' and start['calls_R']==0
               and start['cap']==cap and start['reserve']==RESERVE and start['name']==folder.name
               and start['mode']==mode and start['previous']==prior and signature(start['sources'])==METHOD
               and wave[-1]['status']=='SUCCESS','signed scope')
        modules=start['sources']['s507']
        demand(len(modules)==57,'modules')
        for file,h in modules.items():
            path=(ORIGIN/file).resolve(strict=True)
            demand(HERE in path.parents,'location')
            read(path,h)
        result=wave[-1]['result']
        demand(result['ref']['max_abs_table_delta']==result['maximum']==0
               and all(len(result['roles'][r])==17 for r in ROLES),'parity')
        outputs=[]
        for j,role in enumerate(ROLES):
            seq=wave[1+j*30:31+j*30]
            charge=meter(seq[-1],mode,cap)
            table=registry(folder/role,seq,seen)
            data=signals(table,seq[-1]['timers'],mode,matrix)
            outputs.append(data)
            log('ROLE',mode=mode,role=role,charge=charge,files=348,meter=1333,**data)
        demand(outputs[0]==outputs[1],'disagreement')
        prior[mode]=pin
    demand(len(seen)==156,'total')
    return dict(unique_ids=len(seen),files=2088,readings=7998,permissions=6*31042*12)


def run():
    code={n:digest(read(HERE/n)) for n in ('audit_s507.py','test_audit_s507.py','test_s507_witness.py',
          'audit_c131.py','audit_s504.py','audit_s506_prefix.py','audit_s506_matrix.py')}
    with LOG.open('x') as out:
        def log(status,**fields):
            entry=dict(status=status,at=datetime.now(timezone.utc).isoformat(),calls=0,**fields)
            print(json.dumps(entry,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',inputs=PINS,code=code,method=METHOD,scope='artificial S5-07 only')
        try:
            result=audit(log)
            for path,h in code.items():
                read(HERE/path,h)
            log('SUCCESS',**result)
            print(result)
        except BaseException as e:
            log('STOP',error=repr(e)[:160])
            raise


if __name__=='__main__':
    demand(len(sys.argv)==1,'fixed input list')
    run()

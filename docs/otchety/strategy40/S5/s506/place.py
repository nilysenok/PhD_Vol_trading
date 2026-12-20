"""One serial placement of the 576 generated SHA-bound payloads. No market input."""
import json
import os
import signal
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq

from s506.forecast02 import (HOME,ROLES,TEMP,require,digest,checked_bytes,emit,parse_entry,
                             pins,evidence,panel,payload,generator,PIN,STOP,GIB,SERVICE,
                             META,SAFETY,RESERVE,space,packed,SCRIPT)
from r05_adapter import SOURCE
from c131_budget import Budget,SLOT
from c104_artifacts import directory_sync

DECISION='306aa4460dca9c24c3e46ff53e8037ccaa8e4e0c25ba25d40864c59ba7edb898'
ACT=HOME.parents[1]/'S5_BUDGET06.md'
FORECAST='7256696720b8906b6223841f51cfd7807f3bf1f55338468b2c747142c5adbfb2'
BASE='ed99b8eb857af7f24549fb2e64f808a5d03a4dc7486c041e93a5c73740847161'
RESERVED=RESERVE+GIB
ROOT=TEMP/'placement506_01'
FIELDS='time_ns phase free fall observed estimate logical remaining charge physical cause'.split()


def cost(free,observed,estimate,remaining,charge,physical,pending):
    needed=remaining+SAFETY
    role=max(observed,estimate)+charge+needed>GIB
    volume=free<RESERVED+pending+needed+physical
    return ('PASS','ROLE','VOLUME','BOTH')[int(role)+2*int(volume)]


class Meter(Budget):
    """Report each real reading from C131. Never modify the admission decision."""
    def __init__(self,role,trace):
        self.trace=trace
        self.request=None
        super().__init__(ROOT/role,limit=GIB,reserve=RESERVED,
                         pending=GIB if role=='author' else 0,meter=self.record)

    def check(self,charge=0,physical=0):
        self.request=charge,physical
        try:
            super().check(charge,physical)
        finally:
            self.request=None

    def record(self):
        free=self.available()
        drop=max(0,getattr(self,'last',free)-free)
        observed=self.observed+drop
        if self.request is None:
            phase='FAILURE' if self.trace else 'INITIAL'
            charge=physical=0
            status='OBSERVE'
        else:
            phase='CHECK'
            charge,physical=self.request
            status=cost(free,observed,self.estimate,self.remaining,charge,physical,self.pending)
        self.trace.append([time.monotonic_ns(),phase,free,drop,observed,self.estimate,self.logical,
                           self.remaining,charge,physical,status])
        return free


def replay(trace,pending,success):
    prev=None
    last=total=0
    stops=[]
    for i,(stamp,phase,free,fall,observed,estimate,logical,remaining,a,b,status) in enumerate(trace):
        require(last<=stamp and min(free,estimate,logical,remaining,a,b)>=0 and
                (i==0)==(phase=='INITIAL'),'measurement format')
        new=0 if prev is None else max(0,prev-free)
        total+=new
        require(fall==new and observed==total,'incorrect volume fall')
        if phase=='CHECK':
            require(not stops,'attempt after stop')
            upper=GIB-remaining-SLOT-2*META-a
            lower=RESERVED+pending+remaining+SLOT+2*META+b
            high=observed>upper or estimate>upper
            low=free<lower
            expected='BOTH' if high and low else 'ROLE' if high else 'VOLUME' if low else 'PASS'
            require(status==expected,'admission mismatch')
            if high or low:
                stops.append(i)
        else:
            require(phase in ('INITIAL','FAILURE') and not a and not b and status=='OBSERVE',
                    'unknown measurement')
        prev,last=free,stamp
    if success:
        require(len(trace)>1 and not stops and all(x[1]=='CHECK' for x in trace[1:]),'unclean success')
    return total,stops


def code():
    require(digest(checked_bytes(SOURCE/'c131_budget.py'))==BASE and
            digest(checked_bytes(ACT))==DECISION and SAFETY==SLOT+2*META,'code or act')
    return {**pins(),**{'s506/'+k:digest(checked_bytes(HOME/k)) for k in
            ('place.py','test_place_s506.py','PLACE.md')}}


def plan():
    raw=checked_bytes(HOME/'estimate02.jsonl')
    require(digest(raw)==FORECAST,'estimate SHA')
    records=list(map(parse_entry,raw.splitlines()))
    first,x,u,y,v,end=records
    require(all(r['calls']==0 for r in records) and first['event']=='START' and
            first['code']==pins() and first['diagnostic']==PIN and first['prior']==STOP and
            first['limit']==GIB and first['reserve']==RESERVE and first['generator']==SCRIPT and
            end['event']=='FITS' and end['charges']==[u['charge'],v['charge']]==
            [811241472,911704064],'forecast bindings')
    groups=[]
    for role,diagnostic,shape,result in zip(ROLES,evidence(),(x,y),(u,v)):
        keys,proof=panel(diagnostic)
        items=result['items']
        require(role==shape['role']==result['role'] and shape['event']=='SCHEMA' and
                result['event']=='MEASURED' and len(keys)==len(items)==288 and
                shape['block']==os.statvfs(TEMP).f_frsize==4096 and
                shape['rows']==sum(s[2] for s in keys)==201242944 and
                shape['specs']==[list(s) for s in keys] and shape['bindings']==proof,'verified plan')
        require(sum(x['charge'] for x in items)+SAFETY+SERVICE==result['charge']<=GIB,'role cap')
        for (name,k,n,_),item in zip(keys,items):
            require((name,k,n)==(item['name'],item['kind'],item['rows']) and
                    (item['size']+4095)//4096*4096+META==item['charge'],'plan alignment')
        groups.append((role,keys,items))
    return groups


def materialize(mod,log,role,keys,items):
    trace=[]
    old=time.monotonic()
    target=ROOT/role
    pending=GIB if role=='author' else 0
    files={}
    current='init'
    b=None
    emit(log,'ROLE_START',role=role,pending=pending,free=available())
    try:
        space_for(pending)
        target.mkdir()
        directory_sync(ROOT)
        b=Meter(role,trace)
        bound=sum(x['charge'] for x in items)
        b.plan(bound+SERVICE//2)
        for spec,item in zip(keys,items):
            current=spec[0]+'__'+spec[1]+'.parquet'
            data=payload(mod,spec)
            require(digest(data)==item['sha'] and b.roundup(len(data))+META==item['charge']
                    and len(data)==item['size'],'reproduction '+current)
            bound-=item['charge']
            b.plan(bound+SERVICE//2)
            files[current]=b.write(target/current,data)
            require(files[current]==item['sha'],'write hash')
            del data
        current='inventory'
        require(bound==0 and set(files)|{'emergency.bin'}=={p.name for p in target.iterdir()},
                'extra or missing artifact')
        for (name,kind,n,cols),item in zip(keys,items):
            current=name+'__'+kind+'.parquet'
            content=checked_bytes(target/current)
            require(digest(content)==item['sha']==files[current] and len(content)==item['size'],'file hash')
            table=pq.ParquetFile(pa.BufferReader(content))
            fields=[[q.name,str(q.type),q.nullable] for q in table.schema_arrow]
            require(table.metadata.num_rows==n==item['rows'] and cols==fields,'readback schema')
            del table,content
        current='confirm'
        require(digest(checked_bytes(ACT))==DECISION and Budget.recover(target) is None,'act or recovery')
        b.check()
        require(replay(trace,pending,True)==(b.observed,[]),'meter audit')
        require(b.logical==sum(v['size'] for v in items)+SLOT and
                b.estimate==sum(v['charge'] for v in items)+SAFETY,'bookkeeping')
    except BaseException as e:
        emit(log,'ROLE_STOP',role=role,where=current,reason=repr(e)[:400],count=len(files),
             fields=FIELDS,readings=trace,meter_sha=digest(packed(trace)),
             charged=getattr(b,'charged',None),observed=getattr(b,'observed',None),
             estimate=getattr(b,'estimate',None),logical=getattr(b,'logical',None))
        raise
    emit(log,'ROLE_END',role=role,charged=b.charged,measured=b.observed,estimate=b.estimate,
         logical=b.logical,seconds=time.monotonic()-old,count=len(files),initial=b.initial,
         files=digest(json.dumps(files,sort_keys=True).encode()),fields=FIELDS,readings=trace,
         meter_sha=digest(packed(trace)),remaining=b.remaining,free=b.last)
    print(role,b.charged,b.observed,b.estimate,len(trace),flush=True)


def available():
    v=os.statvfs(TEMP)
    return v.f_bavail*v.f_frsize


def space_for(pending):
    free=available()
    require(free>RESERVED+pending+GIB+SERVICE,'insufficient free space')
    return free


def run(num):
    log=HOME/'place01.jsonl'
    require(num=='01' and TEMP.resolve()==TEMP and not os.path.lexists(log) and
            not os.path.lexists(ROOT),'one new placement')
    fixed=code()
    emit(log,'START',code=fixed,act=DECISION,budget=BASE,limit=GIB,reserve=RESERVED,
         name=ROOT.name,pin=FORECAST,diagnostic=PIN,prior=STOP,free=available())
    try:
        space_for(GIB)
        groups=plan()
        mod=generator()
        space_for(GIB)
        ROOT.mkdir()
        directory_sync(TEMP)
        for args in groups:
            materialize(mod,log,*args)
        require(fixed==code(),'source drift')
        final=available()
        require(final>=RESERVED,'reserve after placement')
    except BaseException as exc:
        emit(log,'INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'ERROR',reason=repr(exc)[:500])
        raise
    emit(log,'SUCCESS',free=final)
    print(digest(checked_bytes(log)))


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])

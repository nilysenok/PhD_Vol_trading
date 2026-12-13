"""Pure fabricated recovery metadata/bytes; not copied native market outputs."""
import json,copy
import numpy as np
from oracle_recovery48 import catalogue,digest
OLD={'run_id':'failed-real-run','sourceSHA':'a'*64,'inputSHA':'b'*64}
NEW={'run_id':'new-real-run','sourceSHA':'c'*64,'inputSHA':'d'*64}
DEPENDENCY={'A_raw_engine':'1'*64,'B_raw_engine':'2'*64,'old_money':'3'*64,'old_teacher':'4'*64}
DATA='5'*64

def encode(values):return ('\n'.join(json.dumps(r,sort_keys=True) for r in values)+'\n').encode()

def event(name,status,identity):return dict(name=name,status=status,**identity,reason='' if status!='blocked_unit' else json.dumps(dict(code='rsi_exit_unknown',was_holding=True,first_event=True,seat_ok=True,timer_age=1,used_valid=[True,False]),sort_keys=True),time_utc='2026-12-13T00:00:00Z')

def ledgers(blocked=()):
    names=[n for n,_ in catalogue()];old=[];new=[]
    for n in names[:8]:old.extend([event(n,'started',OLD),event(n,'completed',OLD)])
    old.append(event(names[8],'started',OLD))
    for n in names[8:]:new.extend([event(n,'started',NEW),event(n,'blocked_unit' if n in blocked else 'completed',NEW)])
    return encode(old),encode(new),[n for n in names if n not in blocked]

def wide():
    dates=np.array(['2020-01-02','2020-01-03','2020-01-06'],dtype='datetime64[D]')
    return dict(dates=dates,mask=np.ones((3,17),bool),scale=17/3,position=np.zeros((3,17)),gross=np.zeros((3,17)),cost=np.zeros((3,17)),entries=np.zeros((3,17)))

def copies(tmp_path):
    source=tmp_path/'old';target=tmp_path/'new';mapping=[]
    files=[n+'/daily.parquet' for n,_ in catalogue()[:8]]+['control'+str(i)+'.json' for i in range(6)]
    for i,leaf in enumerate(files):
        a=source/leaf;b=target/leaf;a.parent.mkdir(parents=True,exist_ok=True);b.parent.mkdir(parents=True,exist_ok=True)
        raw=('fabricated saved byte sentinel '+str(i)).encode();a.write_bytes(raw);b.write_bytes(raw)
        mapping.append(dict(source=str(a),target=str(b),sha256=digest(raw)))
    return source,target,mapping

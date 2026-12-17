"""Durable shared budget/reservations; no network, no automatic orphan repeats."""
from contextlib import contextmanager
from datetime import datetime,timezone
import fcntl,json,os
from pathlib import Path
import uuid
from .spec import TOTAL_CAP,REQUEST_CAP


def stamp(): return datetime.now(timezone.utc).isoformat()


def once(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as out:
        json.dump(value,out,sort_keys=True,indent=2);out.write('\n');out.flush();os.fsync(out.fileno())


def atomic(path,value):
    path=Path(path);temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('x') as out:
        json.dump(value,out,sort_keys=True,indent=2);out.write('\n');out.flush();os.fsync(out.fileno())
    os.replace(temp,path)
    descriptor=os.open(str(path.parent),os.O_RDONLY)
    try:os.fsync(descriptor)
    finally:os.close(descriptor)


class Store:
    def __init__(self,root):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.path=self.root/'budget.json';self.lock=self.root/'budget.lock'

    @contextmanager
    def locked(self):
        with self.lock.open('a+b') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            try:yield
            finally:fcntl.flock(handle,fcntl.LOCK_UN)

    def initialize(self):
        with self.locked():
            assert not self.path.exists(),'existing run/orphan state: no automatic reentry'
            once(self.path,dict(cap=TOTAL_CAP,request_cap=REQUEST_CAP,requests=0,done_bytes=0,
                holds={},finished={},stop=False,created_utc=stamp()))

    def change(self,operation):
        with self.locked():
            state=json.loads(self.path.read_text());value=operation(state)
            assert state['done_bytes']+sum(x['cap'] for x in state['holds'].values())<=state['cap']
            assert state['requests']<=state['request_cap']
            atomic(self.path,state);return value

    def reserve(self,name,cap):
        def update(s):
            assert not s['stop'],'global STOP'
            assert name not in s['holds'] and name not in s['finished'],'no repeat/orphan reservation'
            assert s['done_bytes']+sum(h['cap'] for h in s['holds'].values())+cap<=s['cap'],'global reserve cap'
            s['holds'][name]=dict(cap=cap,used=0,created_utc=stamp())
        self.change(update)

    def request(self,name,request_id,maximum):
        def update(s):
            assert not s['stop'],'global STOP before new HTTP'
            h=s['holds'][name];assert h['cap']-h['used']>=maximum,'sentinel request reserve'
            assert s['requests']<s['request_cap']
            once(self.root/'http_intents'/f'{request_id}.json',dict(reservation=name,maximum=maximum,created_utc=stamp()))
            s['requests']+=1
        self.change(update)

    def consume(self,name,count):
        def update(s):
            h=s['holds'][name];assert h['used']+count<=h['cap'];h['used']+=count
        self.change(update)

    def finish(self,name,status):
        def update(s):
            h=s['holds'].pop(name);s['done_bytes']+=h['used']
            s['finished'][name]=dict(bytes=h['used'],status=status,finished_utc=stamp())
        self.change(update)

    def stop(self):
        self.change(lambda state:state.update(stop=True))

    def snapshot(self):
        with self.locked():return json.loads(self.path.read_text())

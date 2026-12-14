"""One serial, local run. No ETL or historical entry point."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from c104_artifacts import directory_sync


GIB = 2**30
META = 16384
SLOT = 262144
CLEAN = bytes([0xA5])*SLOT
FIELDS = {'status','role','run_id','attempt_id','provenance_sha256','prefix_sha256'}


def ensure(test, message):
    if not test:
        raise ValueError(message)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def amount(x):
    ensure(type(x) is int and x>=0,'Invalid budget')
    return x


def regular(path):
    item = path.lstat()
    ensure(stat.S_ISREG(item.st_mode) and item.st_nlink==1 and path.resolve(strict=True)==path,'Unsafe file')
    return item


def checked_bytes(path):
    info = regular(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd,'rb') as f:
        ensure(os.path.samestat(info,os.fstat(fd)),'File changed')
        payload = f.read()
        end = regular(path)
        ensure(os.path.samestat(info,end) and len(payload)==end.st_size==info.st_size
               and end.st_mtime_ns==info.st_mtime_ns,'File changed')
    return payload


def parse_entry(raw):
    def pairs(items):
        ensure(len(items)==len(dict(items)),'Duplicate journal field')
        return dict(items)
    obj = json.loads(raw,object_pairs_hook=pairs)
    ensure(type(obj) is dict,'Journal object expected')
    return obj


class Budget:
    """Single writer. Charge high-water estimates even if unrelated space is freed."""
    def __init__(self,root,limit=GIB,reserve=GIB,pending=0,*,meter=None,write_fd=None):
        self.root = Path(root)
        ensure(self.root.is_absolute() and self.root.resolve(strict=True)==self.root
               and self.root.is_dir() and not any(self.root.iterdir()),'New empty root required')
        self.identity = self.root.lstat()
        self.limit = amount(limit)
        self.reserve = amount(reserve)
        self.pending = amount(pending)
        self.margin = SLOT+2*META
        self.unit = os.statvfs(self.root).f_frsize
        self.meter = self.available if meter is None else meter
        self.write_fd = os.write if write_fd is None else write_fd
        self.estimate = META
        self.logical = self.observed = self.remaining = 0
        self.stopped = self.used = self.busy = False
        self.initial = self.last = amount(self.meter())
        self.slot = self.root/'emergency.bin'
        self.write(self.slot,CLEAN)
        self.blank = regular(self.slot)
        ensure(512*self.blank.st_blocks>=SLOT and checked_bytes(self.slot)==CLEAN,'Unallocated slot')

    def available(self):
        v = os.statvfs(self.root)
        return v.f_frsize*v.f_bavail

    @property
    def charged(self):
        return max(self.estimate,self.observed)

    def roundup(self,size):
        return ((amount(size)+self.unit-1)//self.unit)*self.unit

    def _measure(self):
        free = amount(self.meter())
        self.observed += max(0,self.last-free)
        self.last = free
        return free

    def check(self,charge=0,physical=0):
        ensure(not self.stopped and not self.used,'Writer stopped')
        free = self._measure()
        needed = self.margin+self.remaining
        if (self.charged+amount(charge)+needed>self.limit or
                free<self.reserve+self.pending+needed+amount(physical)):
            self.stopped = True
            raise OSError('C131 disk budget exhausted')

    def plan(self,remaining):
        """Reserve cost to finish the wave beyond the next admitted operation."""
        self.remaining = amount(remaining)
        self.check()

    def destination(self,path):
        p = Path(path)
        ensure(p.is_absolute() and self.root in p.parents and '..' not in p.parts
               and not os.path.lexists(p) and p.parent.resolve(strict=True)==p.parent
               and p.parent.is_dir() and os.path.samestat(self.identity,self.root.lstat())
               and p.parent.stat().st_dev==self.identity.st_dev,'Not a new local destination')
        return p

    @contextmanager
    def operation(self,charge,physical,logical=0):
        ensure(not self.busy,'Nested admission')
        self.check(charge,physical)
        self.estimate += charge
        self.logical += amount(logical)
        self.busy = True
        try:
            yield
            self.check()
        except BaseException as original:
            self.stopped = True
            try:
                self._measure()
                self.logical = sum(entry[1] or 0 for entry in self._tree().values())
            except BaseException as meter_error:
                if hasattr(original,'add_note'):
                    original.add_note('Failed inventory after interruption: '+repr(meter_error))
            raise
        finally:
            self.busy = False

    def _tree(self):
        ensure(os.path.samestat(self.root.lstat(),self.identity) and
               self.root.resolve(strict=True)==self.root,'Changed root')
        tree = {}
        for folder, dirs, names in os.walk(self.root, onerror=self._fail):
            for name in dirs+names:
                path = Path(folder)/name
                st = path.lstat()
                ensure(not stat.S_ISLNK(st.st_mode) and st.st_dev==self.identity.st_dev,
                       'Invalid group member')
                if stat.S_ISDIR(st.st_mode):
                    tree[path] = (st.st_ino,None,None)
                else:
                    tree[path] = (st.st_ino,st.st_size,digest(checked_bytes(path)))
        return tree

    @staticmethod
    def _fail(error):
        raise error

    @contextmanager
    def group(self,maximum,append=()):
        """Legacy operation admitted for an externally proven full bound, including metadata."""
        before = self._tree()
        allowed = set(map(Path,append))
        ensure(all(p in before and before[p][1] is not None and p!=self.slot for p in allowed),
               'Unknown append destination')
        with self.operation(maximum,maximum):
            yield
            after = self._tree()
            ensure(before.keys()<=after.keys(),'Disappearing artifact')
            cost = 0
            for path,entry in after.items():
                inode,size,h = entry
                if path not in before:
                    cost += META
                    if size is not None:
                        cost += self.roundup(size)
                        self.logical += size
                elif before[path]!=entry:
                    old,n,prior = before[path]
                    ensure(path in allowed and old==inode and size is not None and size>n and
                           digest(checked_bytes(path)[:n])==prior,'Invalid append')
                    cost += META+self.roundup(size-n)+self.unit
                    self.logical += size-n
            if cost>maximum:
                raise OSError('Group exceeded declaration')

    def mkdir(self,path):
        p = self.destination(path)
        with self.operation(META,META):
            p.mkdir(exist_ok=False)
            directory_sync(p.parent)

    def create(self,p,data):
        """Exclusive creation within an admitted operation."""
        ensure(self.busy,'Missing prior admission')
        p = self.destination(p)
        fd = os.open(p,os.O_WRONLY|os.O_NOFOLLOW|os.O_CREAT|os.O_EXCL,0o600)
        try:
            if self.write_fd(fd,data)!=len(data):
                raise OSError('Short write')
            os.fsync(fd)
            ensure(os.path.samestat(regular(p),os.fstat(fd)),'Lost destination')
        finally:
            os.close(fd)
        directory_sync(p.parent)
        ensure(digest(checked_bytes(p))==digest(data),'Content mismatch')

    def write(self,path,data):
        p = self.destination(path)
        ensure(type(data) is bytes,'Expected bytes')
        cost = self.roundup(len(data))+META
        with self.operation(cost,cost,len(data)):
            self.create(p,data)
        return digest(data)

    def _validate(self,record):
        ensure(type(record) is dict and set(record)==FIELDS and
               all(type(v) is str and v for v in record.values()) and
               record['role'] in ('author','independent') and
               record['status'] in ('ERROR','INTERRUPTED') and
               re.fullmatch('[a-f0-9]{64}',record['provenance_sha256']),'Invalid emergency')
        boot = record['attempt_id']=='BOOT'
        path = self.root/('boot.jsonl' if boot else 'selected/lifecycle.jsonl')
        ensure(self.root.resolve(strict=True)==self.root and os.path.samestat(self.root.lstat(),self.identity)
               and path.parent.resolve(strict=True)==path.parent,'Invalid prefix path')
        raw = b'' if boot and not os.path.lexists(path) else checked_bytes(path)
        ensure(digest(raw)==record['prefix_sha256'],'Unbound prefix')
        entries = [parse_entry(line) for line in raw.split(b'\n')[:-1]]
        if raw and not raw.endswith(b'\n'):
            try:
                entries.append(parse_entry(raw.split(b'\n')[-1]))
            except (ValueError,UnicodeDecodeError):
                pass
        hits = [e for e in entries if e.get('attempt_id')==record['attempt_id'] or boot]
        ensure(not any(e.get('status') in ('ERROR','SUCCESS','INTERRUPTED','NOT_RUN') for e in hits),
               'Terminal already exists')
        if len(hits)==2 and not boot and hits[1].get('status')=='PARTIAL_TRACE':
            ensure(all(hits[1].get(k)==record[k] for k in ('run_id','provenance_sha256'))
                   and hits[1].get('name')==hits[0].get('name'),'Foreign partial')
            hits = hits[:1]
        ensure((boot and not entries) or (len(hits)==1 and hits[0]['status']=='START'
               and all(hits[0].get(k)==record[k] for k in ('run_id','provenance_sha256'))
               and hits[0].get('role',record['role'])==record['role']),'Missing matching START')

    def _prefix(self):
        items = [(str(p.relative_to(self.root)),v[1],v[2]) for p,v in self._tree().items() if p!=self.slot]
        return digest(json.dumps(sorted(items),separators=(',',':')).encode())

    def emergency(self,record):
        ensure(not self.used and not self.busy,'Already consumed')
        self._validate(record)
        ensure(self.read_emergency() is None,'Dirty slot')
        body = json.dumps(dict(event=record,tree=self._prefix()),sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        ensure(len(body)+72<=SLOT,'Record too large')
        data = (len(body).to_bytes(8,'big')+body).ljust(SLOT-64,b'\0')
        data += digest(data).encode()
        self.used = True
        fd = os.open(self.slot,os.O_WRONLY|os.O_NOFOLLOW)
        try:
            ensure(os.path.samestat(self.blank,os.fstat(fd)),'Slot replaced')
            if self.write_fd(fd,data)!=len(data):
                raise OSError('Torn emergency')
            os.fsync(fd)
        finally:
            os.close(fd)
        directory_sync(self.root)
        self.estimate += self.margin
        self._measure()
        ensure(self.read_emergency()==record,'Incomplete terminal')

    def read_emergency(self):
        ensure(os.path.samestat(self.blank,regular(self.slot)),'Changed slot')
        raw = checked_bytes(self.slot)
        if raw==CLEAN and not self.used:
            return None
        ensure(len(raw)==SLOT and raw[-64:]==digest(raw[:-64]).encode(),'Torn record')
        n = int.from_bytes(raw[:8],'big')
        ensure(0<n<=SLOT-72 and not any(raw[n+8:-64]),'Wrong slot length')
        envelope = parse_entry(raw[8:n+8])
        ensure(set(envelope)=={'event','tree'} and envelope['tree']==self._prefix(),'Evidence prefix changed')
        record = envelope['event']
        self._validate(record)
        return record

    @classmethod
    def recover(cls,root):
        """Only validate a prior emergency record. Never resume the writer."""
        stub = cls.__new__(cls)
        stub.root = Path(root)
        ensure(stub.root.resolve(strict=True)==stub.root and stub.root.is_dir(),'Recovery root')
        stub.identity = stub.root.lstat()
        stub.slot = stub.root/'emergency.bin'
        stub.blank = regular(stub.slot)
        stub.used = False
        return stub.read_emergency()

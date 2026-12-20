"""One ordered S5 publication. Input adapters require a separate, external gate."""
import json
import os
import uuid

from candidate.pack import BASE,NAMES,limit,project,shared,shape
from candidate.load import encode
from r05_adapter import require,HERE
from r05_replay import TEMP,ROLES
from wave05_store import (registry,directory,canonical,directory_sync,lifecycle_attempts,tree_inventory,
                          Publication,goals,packed,Budget,checked_bytes,digest,parse_entry,regular,SCORES)

SCOPE = 'S5-01:'
PLANNED = tuple(SCOPE+name for name in NAMES)
LOAD = '134f1b8d84d567f39a10cd9f3bc3c5126420e0021cda68e25a9c5bce0eb76d1d'
PHYSICAL = 'bd17c25b12b951015db8cc52a07fc3649b9852d16f7004cbea67bd703f8070d9'
MIB = 1024**2
MODES = ('positive','cash')


def forecast(role):
    def events(name,pin):
        b = checked_bytes(HERE/'candidate'/name)
        require(digest(b)==pin,'forecast hash')
        return [parse_entry(line) for line in b.splitlines()]
    before = events('estimate02.jsonl',LOAD)
    after = events('place01.jsonl',PHYSICAL)
    require(before[-1]['event']=='FITS' and after[0]['pin']==LOAD and after[-1]['event']=='SUCCESS',
            'unproven bound')
    measure, = [v for v in before if v.get('role')==role]
    done, = [v for v in after if v.get('role')==role and v['event']=='ROLE_END']
    require(done['count']==len(measure['items'])==203 and done['charged']<1024*MIB,'role envelope')
    sizes = {}
    for item in measure['items']:
        key = item['name'],item['kind']
        require(limit(*key)==item['rows'] and key not in sizes,'row count')
        sizes[key] = item['charge']
    return sizes


class Books(Publication):
    def __init__(self,budget,role,mode,proof):
        require(role in ROLES and mode in (*MODES,'R') and budget.root.name==role
                and TEMP in budget.root.parents,'scope')
        if mode=='R':
            require(budget.limit==1024*MIB and budget.reserve>=1024*MIB and
                    budget.pending==(1024*MIB if role=='author' else 0) and
                    budget.root.parent.name==proof['grant']['out'].split('/')[-1] and
                    proof['grant']['decision']=='GO' and proof['grant']['role']==role and
                    proof['grant']['calls']==18,'established role')
        self.b,self.role,self.mode = budget,role,mode
        self.due = forecast(role)
        self.root = budget.root/'selected'
        self.logpath = self.root/'lifecycle.jsonl'
        self.boot = self.b.root/'boot.jsonl'
        self.registry = self.b.root/'attempts.csv'
        self.uid = uuid.uuid4().hex
        self.meta = dict(role=role,mode=mode,ids=list(PLANNED),round='S5-01',proof=proof,
                         target_csv=goals(),synthetic=mode!='R')
        self.h = digest(canonical(self.meta).encode())
        self.prefix,self.starts,self.results = {},[],{}
        self.pending,self.common,self.bound = None,None,None
        self.failed = self.closed = self.sealed = False
        self.fixed = {}
        try:
            self.plan()
            self.log('START',boot=True,attempt_id='BOOT',name='BOOT')
            self.b.mkdir(self.root)
            self.save('provenance.json',packed(dict(provenance=self.meta,provenance_sha256=self.h,
                                                    run_id=self.uid)))
            self.log('RUN_START',name='run')
        except BaseException as exc:
            self.aborted(exc)
            raise

    def plan(self):
        # Actual compressed sizes of the small wave are checked for every file.
        allowance = 0 if self.mode in MODES else sum(self.due.values())
        self.b.plan(10*MIB+allowance)

    def save(self,name,blob):
        p = self.root/name
        pin = self.b.write(p,blob)
        self.fixed[p] = regular(p),pin
        return pin

    def guard(self):
        require(not self.failed and not self.closed,'sealed')
        self.b.check()
        for p,pin in self.prefix.items():
            require(digest(checked_bytes(p))==pin,'journal')
        if self.starts:
            require(checked_bytes(self.registry)==registry(self.starts,self.mode),'csv')
        for p,(st,pin) in self.fixed.items():
            require(os.path.samestat(st,regular(p)) and digest(checked_bytes(p))==pin,'artifact')

    def inputs(self,source):
        require(not self.bound and not self.starts,'inputs already supplied')
        self.guard()
        self.bound = self.save('sources.json',packed(source))
        self.guard()

    def save_book(self,name,folder,tables):
        require(name==NAMES[len(self.results)] and 'positions' in tables,'book')
        self.b.mkdir(folder)
        inventory = {}
        data = dict(tables)
        if name==BASE:
            self.common = shared(tables['positions'])
            metadata = None
        else:
            data['vector'],metadata = project(self.common,data.pop('positions'),self.role,name)
        require(set(data)=={k for q,k in self.due if q==name},'table inventory')
        for k,frame in sorted(data.items()):
            require(len(frame)<=limit(name,k),'table envelope '+k)
            info = shape(frame)
            payload = encode(frame,k)
            rel = (folder/(k+'.parquet')).relative_to(self.root)
            del self.due[name,k]
            self.plan()
            pin = self.save(rel,payload)
            inventory[k] = dict(path=str(rel),sha256=pin,columns=info['columns'],
                                rows=info['rows'],dtypes=info['types'])
        return inventory,metadata

    def attempt(self,name,call,gate,announce):
        require(self.bound and not self.pending and len(self.starts)==len(self.results)<len(NAMES)
                and NAMES[len(self.starts)]==name,'attempt order')
        gate()
        self.guard()
        row = dict(name=SCOPE+name,strategy='S5',attempt_id=uuid.uuid4().hex,inputs=self.bound)
        self.pending = row
        folder = self.root/directory(row)
        try:
            start = self.log('START',**row)
            self.starts.append(start)
            self.b.mkdir(folder)
            self.save(folder.name+'/START.json',packed(start))
            content = registry(self.starts,self.mode)
            before = registry(self.starts[:-1],self.mode) if len(self.starts)>1 else b''
            require(content.startswith(before),'CSV prefix')
            self.extend(self.registry,content[len(before):])
            gate()
            self.guard()
            announce(start,self.prefix[self.registry])
            tables,score,extra = call(name)
            require(SCORES<=score.keys(),'score fields')
            records,projection = self.save_book(name,folder/'primary',tables)
            value = dict(metrics=score,artifacts=records,metadata=extra,projection=projection)
            manifest = dict(**row,run_id=self.uid,provenance_sha256=self.h,views=dict(primary=value))
            pin = self.save(folder.name+'/manifest.json',packed(manifest))
            self.guard()
            self.log('SUCCESS',**row,manifest=folder.name+'/manifest.json',manifest_sha256=pin)
            self.results[SCOPE+name] = dict(primary=score)
            self.pending = None
        except BaseException as exc:
            self.failed = True
            if (not self.b.stopped and self.starts and self.starts[-1]['attempt_id']==row['attempt_id']
                and folder.is_dir()):
                self.failure(exc,folder)
            raise

    def finish(self):
        require(tuple(self.results)==PLANNED and not self.pending and not self.due,'incomplete')
        self.guard()
        raw = checked_bytes(self.logpath)
        attempts = lifecycle_attempts(list(map(parse_entry,raw.splitlines())))
        result = self.save('result.json',packed(self.results))
        completion = dict(lifecycle_prefix_sha256=digest(raw),lifecycle_prefix_size=len(raw),
                          attempts=attempts,inventory=tree_inventory(self.root))
        seal = self.save('completion.json',packed(completion))
        self.log('RUN_SUCCESS',name='run',result_sha256=result,completion_sha256=seal)
        self.sealed = True
        self.log('SUCCESS',boot=True,attempt_id='BOOT',name='BOOT',completion_sha256=seal)
        self.closed = True

    def aborted(self,error):
        require(not self.closed,'closed')
        if not self.b.stopped and not self.pending and not self.sealed and self.logpath.is_file():
            marker = 'INTERRUPTED' if isinstance(error,(KeyboardInterrupt,SystemExit)) else 'ERROR'
            try:
                self.log('RUN_'+marker,name='run',not_run=list(PLANNED[len(self.starts):]))
                self.log(marker,boot=True,attempt_id='BOOT',name='BOOT',exception=type(error).__name__)
                self.closed = self.failed = True
                return
            except BaseException:
                self.b.stopped = True
        self.b.stopped = True
        super().aborted(error)

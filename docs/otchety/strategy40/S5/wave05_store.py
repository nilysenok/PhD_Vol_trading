"""One fixed S5 role. Boot, per-attempt accounting, checksummed publication and crash slot."""
import csv
import io
import os
import uuid

from r05_adapter import HERE, bind, require
from r05_replay import TEMP

bind()
from c104_artifacts import canonical, directory_sync, lifecycle_attempts, tree_inventory
from c104_registry import HEADER
from c118_stage import MONEY, TRACE, SCORES
from c131_budget import Budget, GIB, META, checked_bytes, digest, parse_entry, regular
from c131_stage import Publication, Writer, packed, goals, standard_facts
from ctrl05_run import NAME, VIEWS
from archive_r import clone as native_clone

REF = 'C118:S5-1'
PLAN = (NAME,REF)


LIMITS = HERE.parent/'S6/preflight/limit02.jsonl'
LIMIT_PIN = 'c228ea315023cfccb43a7a4cdb5626a561a5b441e3761319d0f60b4696e890bc'


def strict_clone(src, dst):
    if native_clone(src,dst) is not True:
        raise OSError('clonefile not supported')
    return True


def forecast(role):
    raw = checked_bytes(LIMITS)
    require(digest(raw)==LIMIT_PIN,'forecast checksum')
    source, = [e for e in map(parse_entry,raw.splitlines()) if e.get('role')==role]
    result = {}
    for entry in source['entries']:
        policy,view,k = entry['key'].split('/')
        if policy not in ('CTRL','REF118') or k in ('day_hours','flags','edges'):
            continue
        tag = NAME if policy=='CTRL' else REF
        rows = entry['rows']*(2 if k=='crossings' else 1)
        cost = entry['charge']*(2 if k in ('evening','crossings') else 1)
        result[tag,view,k] = rows,cost
    expected = 813780992 if role=='author' else 903139328
    require(len(result)==76 and sum(x[1] for x in result.values())==expected,'estimate')
    return result


def registry(starts, mode):
    buf = io.StringIO(newline='')
    writer = csv.writer(buf)
    writer.writerow(HEADER)
    for i, s in enumerate(starts, 1):
        label = f"{s['name']}; START; {mode}; {s['role']}"
        for key in ('attempt_id','run_id','provenance_sha256'):
            label += '; '+key+'='+s[key]
        writer.writerow([i,label,*['']*6])
    return buf.getvalue().encode()


def directory(event):
    return 'id_'+event['name'].encode().hex()+'_'+event['attempt_id']


class Role(Publication):
    """Reuse audited append, failure, emergency, and table formats. All policy IDs are S5."""
    def __init__(self, base, mode, role, evidence, budget=Budget):
        require(role in ('author','independent') and mode in ('R','positive','cash')
                and TEMP in base.parents and base.name==role, 'unexpected role root')
        self.b = budget(base, pending=GIB if role=='author' else 0)
        self.due = forecast(role)
        self.replan()
        self.root = base/'selected'
        self.role, self.mode = role, mode
        self.uid = uuid.uuid4().hex
        self.meta = dict(role=role, mode=mode, round='S5-CHECK', synthetic=mode!='R',
                         ids=list(PLAN), target_csv=goals(), proof=evidence)
        self.h = digest(canonical(self.meta).encode())
        self.prefix, self.starts, self.results, self.pending = {}, [], {}, None
        self.boot, self.logpath, self.registry = base/'boot.jsonl', self.root/'lifecycle.jsonl', base/'attempts.csv'
        self.failed = self.closed = self.sealed = False
        self.sources = None
        try:
            self.log('START',boot=True,attempt_id='BOOT',name='BOOT')
            self.b.mkdir(self.root)
            self.writer = Writer(self.root,self.b,clone=strict_clone)
            self.b.write(self.root/'provenance.json', self.provenance())
            self.log('RUN_START', name='run')
        except BaseException as e:
            self.aborted(e)
            raise

    def probe(self):
        require(not self.starts and not self.sources,'probe before ETL')
        self.guard()
        src,dst = self.b.root/'probe.bin',self.b.root/'clone.bin'
        raw = bytes(range(256))*256
        self.b.write(src,raw)
        cost = META+self.b.roundup(len(raw))
        with self.b.operation(cost,cost,len(raw)):
            self.writer.clone(src,self.b.destination(dst))
            directory_sync(self.b.root)
            require(not os.path.samestat(regular(src),regular(dst)) and
                    checked_bytes(src)==checked_bytes(dst)==raw,'clone probe')

    def replan(self):
        self.b.plan(8*1024**2 + sum(x[1] for x in self.due.values()))

    def save_tables(self, folder, tables):
        if folder.name=='partial':
            return super().save_tables(folder,tables)
        self.b.mkdir(folder)
        result = {}
        for k,frame in sorted(tables.items()):
            key = self.pending['name'],folder.name,k
            require(key in self.due and len(frame)<=self.due[key][0],'row envelope '+k)
            del self.due[key]
            self.replan()
            cols = list(frame)
            if k=='positions':
                frame = frame[[c for c in cols if c!='position']+['position']]
            result[k] = self.writer.write(frame,folder/(k+'.parquet'))
            result[k]['input_columns'] = cols
        return result

    def provenance(self):
        return packed(dict(run_id=self.uid, provenance_sha256=self.h, provenance=self.meta))

    def guard(self):
        require(not self.failed and not self.closed, 'sealed role')
        self.b.check()
        for path, pin in self.prefix.items():
            require(digest(checked_bytes(path))==pin,'changed journal')
        require(checked_bytes(self.root/'provenance.json')==self.provenance(), 'changed proof')
        if self.sources:
            require(digest(checked_bytes(self.root/'sources.json'))==self.sources,'source drift')
        if self.starts:
            require(checked_bytes(self.registry)==registry(self.starts,self.mode),'changed CSV')
        for s in self.starts:
            require(checked_bytes(self.root/directory(s)/'START.json')==packed(s), 'changed START')
        for p,(st,h) in self.writer.known.items():
            require(os.path.samestat(st,regular(p)) and digest(checked_bytes(p))==h,'changed artifact')

    def inputs(self, source):
        require(not self.starts and not self.sources,'already started')
        self.guard()
        self.sources = self.b.write(self.root/'sources.json', packed(source))
        self.guard()

    def attempt(self, name, call, score, gate):
        require(self.sources and not self.pending and len(self.results)<len(PLAN)
                and len(self.starts)==len(self.results) and name==PLAN[len(self.results)], 'wrong order')
        gate()
        self.guard()
        identity = dict(name=name,strategy='S5',attempt_id=uuid.uuid4().hex)
        self.pending = identity
        folder = self.root/directory(identity)
        try:
            start = self.log('START',**identity)
            self.starts.append(start)
            self.b.mkdir(folder)
            self.b.write(folder/'START.json', packed(start))
            content = registry(self.starts,self.mode)
            before = registry(self.starts[:-1],self.mode) if len(self.starts)>1 else b''
            require(content.startswith(before),'CSV prefix')
            self.extend(self.registry,content[len(before):])
            gate()
            self.guard()
            value = call()
            expected = VIEWS if name==NAME else ('primary',)
            require(tuple(value['views'])==expected, 'wrong views')
            views = {}
            for tag in expected:
                data = value['views'][tag]
                require(MONEY | (TRACE if name==REF else {'source_calendar'}) <= set(data['tables']),
                        'missing monetary or trace tables')
                tables = dict(data['tables'])
                if name==NAME and tag in VIEWS[:3]:
                    x = standard_facts(tables['positions'],data['market'])
                    tables['positions'] = x[[k for k in x if k!='position']+['position']]
                records = self.save_tables(folder/tag, tables)
                require(all(x['columns']==x['input_columns'] for x in records.values()),
                        'noncanonical columns')
                views[tag] = dict(artifacts=records, metadata=data['metadata'])
            scores = score(value,'S5')
            require(set(scores)==set(expected) and all(SCORES<=m.keys() for m in scores.values()),
                    'incomplete scores')
            for tag in views:
                views[tag]['metrics'] = scores[tag]
            manifest = dict(**identity, run_id=self.uid, provenance_sha256=self.h, views=views,
                            metadata=value.get('metadata',{}))
            pin = self.b.write(folder/'manifest.json',packed(manifest))
            self.guard()
            self.log('SUCCESS',**identity,manifest=folder.name+'/manifest.json',manifest_sha256=pin)
            self.results[name] = scores
            self.pending = None
        except BaseException as exc:
            self.failed = True
            if not self.b.stopped and self.starts and self.starts[-1]['attempt_id']==identity['attempt_id']:
                partial = getattr(exc,'c118_partial',None)
                if partial and folder.is_dir():
                    self.save_tables(folder/'partial',partial)
                if folder.is_dir():
                    self.failure(exc,folder)
            raise

    def finish(self):
        require(tuple(self.results)==PLAN and not self.pending and not self.due,'incomplete')
        self.guard()
        raw = checked_bytes(self.logpath)
        attempts = lifecycle_attempts(list(map(parse_entry,raw.splitlines())))
        result = self.b.write(self.root/'result.json',packed(self.results))
        completion = dict(lifecycle_prefix_sha256=digest(raw),lifecycle_prefix_size=len(raw),
                          attempts=attempts, inventory=tree_inventory(self.root))
        seal = self.b.write(self.root/'completion.json',packed(completion))
        self.log('RUN_SUCCESS',name='run',result_sha256=result,completion_sha256=seal)
        self.sealed = True
        self.log('SUCCESS',boot=True,attempt_id='BOOT',name='BOOT',completion_sha256=seal)
        self.closed = True

    def aborted(self, error):
        require(not self.closed, 'already closed')
        if not self.b.stopped and not self.pending and not self.sealed and self.logpath.is_file():
            status = 'INTERRUPTED' if isinstance(error,(KeyboardInterrupt,SystemExit)) else 'ERROR'
            try:
                self.log('RUN_'+status,name='run',not_run=list(PLAN[len(self.starts):]))
                self.log(status,boot=True,attempt_id='BOOT',name='BOOT',exception=type(error).__name__)
                self.closed = self.failed = True
                return
            except BaseException:
                self.b.stopped = True
        # The inherited emergency path only uses BOOT and the current attempt prefix.
        self.b.stopped = True
        super().aborted(error)

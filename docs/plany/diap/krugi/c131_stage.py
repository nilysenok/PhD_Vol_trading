"""Only generated C131 integration. No path for loading the market."""
import csv
import io
import json
import os
from pathlib import Path
import uuid

from c104_artifacts import (canonical, directory_sync, lifecycle_attempts, safe_component,
                            tree_inventory, verify_target, verify_completion, verify_table)
from c104_registry import HEADER
from c112_spec import VIEWS
from c128_stage import MONEY, SCORES, TRACE
from c128_summary import primary_screen
from c131_budget import Budget, META, checked_bytes, digest, ensure, parse_entry, regular
from c131_storage import Writer


HERE = Path(__file__).resolve().parent
ALL = tuple('C131:'+key+'-S6' for key in 'CTRL REF118 BASE LEFT RIGHT OLD DAY T'.split())
EXTRA = TRACE|{'day_hours','crossings','flags','edges'}
TARGET = '2894f1c38f34879663a720825b007f9523a9b150dfe0c4df1411608a70fe65e0'
DESCRIPTOR = '0205b070e2dafff65868fd876640c17fa2360c0be0e726ef1ae1af4f2e2c6207'


def packed(obj):
    return (canonical(obj)+'\n').encode()


def goals():
    raw = checked_bytes(HERE.parent/'celi_chestnyj.csv')
    ensure(digest(raw)==TARGET,'Changed owner targets')
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    values = {}
    for r in rows:
        values.setdefault(r['strategiya'],{})[r['pokazatel']] = float(r['znachenie'])
    result = dict(bytes_hex=raw.hex(),sha256=TARGET,rows=rows,values=values)
    verify_target(result)
    return result


def accounting(starts):
    out = io.StringIO(newline='')
    writer = csv.writer(out)
    writer.writerow(HEADER)
    for i,rec in enumerate(starts,1):
        txt = rec['name']+'; START; synthetic T-S6'
        for k in ('attempt_id','run_id','provenance_sha256'):
            txt += '; '+k+'='+rec[k]
        writer.writerow([i,txt,*['']*6])
    return out.getvalue().encode()


def expect(data,name):
    return set(data)==(set(VIEWS) if name==ALL[0] else {'primary'})


def validate(result,name):
    ensure(expect(result['views'],name),'Wrong view IDs')
    for view in result['views'].values():
        ensure(MONEY<=view['tables'].keys(),'Missing financial evidence')
        if name!=ALL[0]:
            ensure(EXTRA<=view['tables'].keys() and view['metadata']['policy_id']==name
                   and view['metadata']['feature_version']=='C131:T-S6:1','Missing policy evidence')


STANDARD_FACTS = ('P R1 S1 R2 S2 atr obem_sr tr_bum_50 tr_bum_100 tr_bum_200 '
                  'tr_rynok_50 tr_rynok_100 tr_rynok_200 vwap_den vwap_ned vwap_mes ind_izm').split()


def standard_facts(frame,market):
    """Preserve all of E's own feature inputs, without reconstructing the decisions."""
    import pandas as pd
    pieces = []
    ensure(set(frame.ticker)==set(market['bary']),'Standard universe')
    for ticker,part in frame.groupby('ticker',sort=False):
        source = market['bary'][ticker].reset_index(drop=True)
        ensure(part.bar.tolist()==list(range(len(source))) and
               part.vremya.reset_index(drop=True).equals(source.vremya),'Standard order')
        piece = source[STANDARD_FACTS].copy()
        piece.index = part.index
        pieces.append(piece)
    expanded = pd.concat(pieces).reindex(frame.index)
    present = set(frame)&set(STANDARD_FACTS)
    if present:
        ensure(len(present)==len(STANDARD_FACTS) and frame[STANDARD_FACTS].equals(expanded),
               'Changed standard facts')
        return frame
    return pd.concat([frame,expanded],axis=1)


class Publication:
    """One isolated sequential publication. No historical driver."""
    def __init__(self,budget,role,kind):
        ensure(kind in ('cash','positive') and role in ('author','independent'),'Synthetic only')
        self.b = budget
        self.root = budget.root/'selected'
        self.role = role
        self.kind = kind
        self.uid = uuid.uuid4().hex
        self.meta = dict(synthetic=True,role=role,kind=kind,round='C131',ids=ALL,
                         descriptors_sha256=DESCRIPTOR,target_csv=goals())
        self.h = digest(canonical(self.meta).encode())
        self.prefix = {}
        self.starts = []
        self.results = {}
        self.pending = None
        self.boot = self.b.root/'boot.jsonl'
        self.logpath = self.root/'lifecycle.jsonl'
        self.registry = self.b.root/'attempts.csv'
        self.failed = self.sealed = self.closed = False
        try:
            self.log('START',boot=True,attempt_id='BOOT',name='BOOT')
            self.b.mkdir(self.root)
            self.writer = Writer(self.root,self.b)
            self.b.write(self.root/'provenance.json',packed(dict(run_id=self.uid,
                         provenance_sha256=self.h,provenance=self.meta)))
            self.log('RUN_START',name='run')

        except BaseException as e:
            self.failed = True
            self.aborted(e)
            raise

    def extend(self,path,data):
        if path not in self.prefix:
            self.b.write(path,data)
        else:
            before = checked_bytes(path)
            ensure(digest(before)==self.prefix[path],'Modified journal')
            size = self.b.roundup(len(data))+META+self.b.unit
            with self.b.operation(size,size,len(data)):
                item = regular(path)
                fd = os.open(path,os.O_WRONLY|os.O_APPEND|os.O_NOFOLLOW)
                try:
                    ensure(os.path.samestat(item,os.fstat(fd)),'Replaced journal')
                    if self.b.write_fd(fd,data)!=len(data):
                        raise OSError('Short journal append')
                    os.fsync(fd)
                finally:
                    os.close(fd)
                directory_sync(path.parent)
                ensure(checked_bytes(path)==before+data,'Journal damaged')
        self.prefix[path] = digest(checked_bytes(path))

    def log(self,status,boot=False,**detail):
        row = dict(status=status,role=self.role,run_id=self.uid,provenance_sha256=self.h,**detail)
        self.extend(self.boot if boot else self.logpath,packed(row))
        return row

    def save_tables(self,folder,tables):
        self.b.mkdir(folder)
        records = {}
        for key,f in sorted(tables.items()):
            orig = list(f.columns)
            if key=='positions':
                ensure(f.columns.is_unique and 'position' in orig,'Position schema')
                f = f[[col for col in orig if col!='position']+['position']]
            item = self.writer.write(f,folder/(safe_component(key)+'.parquet'))
            item['input_columns'] = orig
            records[key] = item
        return records

    def _guard(self):
        for path,h in self.prefix.items():
            ensure(digest(checked_bytes(path))==h,'Lost journal prefix')
        ensure(checked_bytes(self.registry)==accounting(self.starts),'Wrong CSV')
        ensure(checked_bytes(self.root/'provenance.json')==packed(dict(run_id=self.uid,
               provenance_sha256=self.h,provenance=self.meta)),'Wrong provenance')
        for rec in self.starts:
            item = self.root/('id_'+rec['name'].encode().hex()+'_'+rec['attempt_id'])
            ensure(checked_bytes(item/'START.json')==packed(rec),'Wrong START')
        successes = {}
        for e in map(parse_entry,checked_bytes(self.logpath).splitlines()):
            if e['status']=='SUCCESS':
                raw = checked_bytes(self.root/e['manifest'])
                ensure(digest(raw)==e['manifest_sha256'],'Manifest changed')
                manifest = parse_entry(raw)
                successes[e['name']] = {k:v['metrics'] for k,v in manifest['views'].items()}
        ensure(canonical(successes)==canonical(self.results),'Metrics mismatch')
        for path,(st,h) in self.writer.known.items():
            ensure(os.path.samestat(st,regular(path)) and digest(checked_bytes(path))==h,'Table changed')

    def attempt(self,name,call,score):
        ensure(not self.failed and not self.closed and len(self.results)<len(ALL) and
               len(self.starts)==len(self.results) and name==ALL[len(self.results)]
               and not self.pending,'Wrong order')
        attempt = uuid.uuid4().hex
        folder = self.root/('id_'+name.encode().hex()+'_'+attempt)
        identity = dict(name=name,strategy='S6',attempt_id=attempt)
        self.pending = identity
        try:
            start = self.log('START',**identity)
            self.starts.append(start)
            self.b.mkdir(folder)
            self.b.write(folder/'START.json',packed(start))
            content = accounting(self.starts)
            prior = b'' if len(self.starts)==1 else accounting(self.starts[:-1])
            ensure(content.startswith(prior),'Accounting prefix')
            self.extend(self.registry,content[len(prior):])
            value = call()
            validate(value,name)
            views = {}
            for v,view in value['views'].items():
                tables = dict(view['tables'])
                if name==ALL[0] and v in VIEWS[:3] and 'market' in view:
                    tables['positions'] = standard_facts(tables['positions'],view['market'])
                records = self.save_tables(folder/safe_component(v),tables)
                views[v] = dict(artifacts=records,metadata=view['metadata'])
            metrics = score(value,'S6')
            ensure(expect(metrics,name) and all(SCORES<=m.keys() for m in metrics.values()),'Scores')
            if name==ALL[-1]:
                metrics['primary']['primary_screen'] = primary_screen(
                    metrics['primary'],self.results[ALL[0]][VIEWS[-1]],'S6')
            for v in views:
                views[v]['metrics'] = metrics[v]
            record = dict(**identity,views=views,run_id=self.uid,provenance_sha256=self.h,
                          metadata=value.get('metadata',{}))
            h = self.b.write(folder/'manifest.json',packed(record))
            self._guard()
            self.log('SUCCESS',**identity,manifest=folder.name+'/manifest.json',manifest_sha256=h)
            self.pending = None
            self.results[name] = metrics
        except BaseException as e:
            self.failed = True
            if not self.b.stopped and self.starts and self.starts[-1]['attempt_id']==attempt:
                partial = getattr(e,'c131_partial',{})
                if partial:
                    files = self.save_tables(folder/'partial',partial)
                    part = dict(**identity,run_id=self.uid,provenance_sha256=self.h,artifacts=files,
                                damage=getattr(e,'c131_damage',None),ticker=getattr(e,'c131_partial_ticker',None))
                    h = self.b.write(folder/'partial.json',packed(part))
                    self.log('PARTIAL_TRACE',**identity,manifest=folder.name+'/partial.json',manifest_sha256=h)
                self.failure(e,folder)
            raise

    def failure(self,e,folder):
        status = 'INTERRUPTED' if isinstance(e,(KeyboardInterrupt,SystemExit)) else 'ERROR'
        files = {str(f.relative_to(self.root)):digest(checked_bytes(f))
                 for f in folder.rglob('*') if f.is_file()}
        row = dict(**self.pending,files=files,exception=type(e).__name__,message=str(e),
                   failure_manifest=folder.name+'/failure.json')
        self.b.write(folder/'failure.json',packed(dict(**row,status=status,role=self.role,
                     run_id=self.uid,provenance_sha256=self.h)))
        self.log(status,**row)
        self.pending = None

    def finish(self):
        ensure(not self.closed and not self.failed and tuple(self.results)==ALL and not self.pending,'Incomplete wave')
        self._guard()
        raw = checked_bytes(self.logpath)
        attempts = lifecycle_attempts(list(map(parse_entry,raw.split(b"\n")[:-1])))
        result = self.b.write(self.root/'result.json',packed(self.results))
        completion = dict(lifecycle_prefix_sha256=digest(raw),lifecycle_prefix_size=len(raw),
                          attempts=attempts,inventory=tree_inventory(self.root))
        seal = self.b.write(self.root/'completion.json',packed(completion))
        self.log('RUN_SUCCESS',name='run',result_sha256=result,completion_sha256=seal)
        self.sealed = True
        self.log('SUCCESS',boot=True,attempt_id='BOOT',name='BOOT',completion_sha256=seal)

        self.closed = True

    def aborted(self,error):
        ensure(not self.closed,'Already terminated')
        self.failed = self.closed = True
        status = 'INTERRUPTED' if isinstance(error,(KeyboardInterrupt,SystemExit)) else 'ERROR'
        if not self.b.stopped and not self.pending and not self.sealed and self.logpath.exists():
            try:
                self.log('RUN_'+status,name='run',not_run=list(ALL[len(self.starts):]))
                self.log(status,boot=True,attempt_id='BOOT',name='BOOT',exception=type(error).__name__)
                return
            except Exception:
                pass
        path,attempt = self.boot,'BOOT'
        if self.pending and self.logpath.exists():
            raw = checked_bytes(self.logpath)
            hits = [e['status'] for e in map(parse_entry,raw.split(b"\n")[:-1])
                    if e.get('attempt_id')==self.pending['attempt_id']]
            if hits in (['START'],['START','PARTIAL_TRACE']):
                path,attempt = self.logpath,self.pending['attempt_id']
        raw = checked_bytes(path) if path.exists() else b''
        if attempt=='BOOT' and any(parse_entry(x)['status'] in ('SUCCESS','ERROR','INTERRUPTED')
                                  for x in raw.split(b"\n")[:-1]):
            return
        self.b.emergency(dict(role=self.role,status=status,provenance_sha256=self.h,
                         prefix_sha256=digest(raw),run_id=self.uid,attempt_id=attempt))


def generate(budget,kind,role):
    """Only deterministic fixtures. No historical source selection or loader."""
    pub = Publication(budget,role,kind)
    try:
        from c131_generated import demo
        if role=='author':
            import c131_pipeline as implementation
        else:
            import c131_independent_pipeline as implementation
        full,standard,original,descriptors = demo(kind)
        fixed = checked_bytes(HERE/'c131_generated_descriptors.json')
        ensure(digest(fixed)==DESCRIPTOR and canonical(descriptors)==canonical(json.loads(fixed)),'Descriptors')
        ops = implementation.callbacks(full,standard,original,descriptors)
        ensure(tuple(ops)==ALL,'Order')
        for name,op in ops.items():
            pub.attempt(name,op,implementation.score_result)
        pub.finish()
    except BaseException as error:
        pub.aborted(error)
        raise
    return pub.root

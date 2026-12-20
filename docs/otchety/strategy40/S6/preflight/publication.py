"""Role-local C131 publication. Inherits the original append, failure and completion protocols."""
import csv
import io
import uuid
from pathlib import Path

from envelope import ROLES, TEMP, require, sha, limit
from rupture import strict_clone, forecast
from c104_artifacts import canonical, safe_component, verify
from c104_registry import HEADER
from c131_budget import Budget, checked_bytes, parse_entry, GIB, META, ensure, digest
from c131_storage import Writer
from c131_stage import (Publication, ALL, VIEWS, SCORES, STANDARD_FACTS, packed, goals, expect,
                        validate, primary_screen, standard_facts)
from c131_integration import (table, binding, read, NAMES, AGAINST, PREDICATE, read_analysis)


class WaveBudget(Budget):
    """Charge the size of the nearest actual payload and forecast all subsequent tables."""
    def __init__(self, base, role, pin):
        require(role in ROLES and TEMP in base.parents and base.name==role,'role budget identity')
        data = forecast(pin)[ROLES.index(role)]
        super().__init__(base,pending=GIB if role=='author' else 0)
        self.due = {e['key']:e['charge'] for e in data['entries']}
        self.replan()

    def replan(self):
        # Additional 12 MiB for all non-Parquet files, metadata and post-publication proof.
        self.plan(sum(self.due.values())+12*1024**2)

    def settle(self, name, view, table, count):
        policy = 'analysis' if name=='analysis' else name[5:-3]
        require(count<=limit(policy,view,table),'row envelope '+table)
        self.due.pop('/'.join((policy,view,table)))
        self.replan()


def accounting(starts,scope):
    buf = io.StringIO(newline='')
    writer = csv.writer(buf)
    writer.writerow(HEADER)
    for i,rec in enumerate(starts,1):
        txt = rec['name']+'; START; '+scope+' T-S6'
        for key in ('attempt_id','run_id','provenance_sha256'):
            txt += '; '+key+'='+rec[key]
        writer.writerow([i,txt,*['']*6])
    return buf.getvalue().encode()


class Session(Publication):
    def __init__(self,budget,meta):
        self.b = budget
        self.root = budget.root/'selected'
        self.role,self.kind = meta['role'],meta['kind']
        require(self.kind in ('positive','cash','R') and self.role in ROLES,'scope')
        self.meta = dict(meta,round='C131',ids=ALL,target_csv=goals())
        self.h = sha(canonical(self.meta).encode())
        self.uid = uuid.uuid4().hex
        self.prefix,self.starts,self.results = {},[],{}
        self.pending = None
        self.boot = self.b.root/'boot.jsonl'
        self.logpath = self.root/'lifecycle.jsonl'
        self.registry = self.b.root/'attempts.csv'
        self.failed = self.sealed = self.closed = False
        try:
            self.log('START',boot=True,attempt_id='BOOT',name='BOOT')
            self.b.mkdir(self.root)
            self.writer = Writer(self.root,self.b,clone=strict_clone)
            self.b.write(self.root/'provenance.json',packed(dict(run_id=self.uid,
                         provenance_sha256=self.h,provenance=self.meta)))
            self.log('RUN_START',name='run')
        except BaseException as e:
            self.aborted(e)
            raise

    def record_inputs(self, evidence):
        self.selected_sha = self.b.write(self.root/'sources.json',packed(evidence))

    def guard(self):
        require(sha(checked_bytes(self.root/'sources.json'))==self.selected_sha,'changed sources')
        for path,h in self.prefix.items():
            require(sha(checked_bytes(path))==h,'changed journal')
        require(checked_bytes(self.registry)==accounting(self.starts,self.kind),'attempt CSV')
        for rec in self.starts:
            item = self.root/('id_'+rec['name'].encode().hex()+'_'+rec['attempt_id'])
            require(checked_bytes(item/'START.json')==packed(rec),'attempt START')
        require(checked_bytes(self.root/'provenance.json')==packed(dict(run_id=self.uid,
                provenance_sha256=self.h,provenance=self.meta)),'changed provenance')

    def _guard(self):
        self.guard()
        successes = {}
        for e in map(parse_entry,checked_bytes(self.logpath).splitlines()):
            if e['status']=='SUCCESS':
                record = parse_entry(read(self.root/e['manifest'],e['manifest_sha256']))
                successes[e['name']] = {k:v['metrics'] for k,v in record['views'].items()}
        require(canonical(successes)==canonical(self.results),'metrics mismatch')
        for path in self.writer.known:
            self.writer._prior(path)

    def save_tables(self,folder,tables):
        self.b.mkdir(folder)
        entries = {}
        for name,frame in sorted(tables.items()):
            if folder.name!='partial':
                self.b.settle(self.pending['name'],folder.name,name,len(frame))
            cols = list(frame)
            if name=='positions':
                require(frame.columns.is_unique and 'position' in cols,'position')
                frame = frame[[k for k in cols if k!='position']+['position']]
            item = self.writer.write(frame,folder/(safe_component(name)+'.parquet'))
            item['input_columns'] = cols
            entries[name] = item
        return entries

    # Adapted from c131_stage.Publication.attempt for role-specific CSV and pre-callback check.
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
            content = accounting(self.starts,self.kind)
            prior = b'' if len(self.starts)==1 else accounting(self.starts[:-1],self.kind)
            ensure(content.startswith(prior),'Accounting prefix')
            self.extend(self.registry,content[len(prior):])
            self.guard()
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


# c131_integration saved/analysis protocol with explicit input evidence and remaining budget.
def saved(base,role,kind):
    root = base/'selected'
    ensure(Budget.recover(base) is None,'Emergency publication')
    proof = parse_entry(read(root/'provenance.json'))
    uid,h = proof['run_id'],proof['provenance_sha256']
    expected = proof['provenance']
    ensure(expected['role']==role and expected['kind']==kind and expected['ids']==list(ALL)
           and expected['round']=='C131' and expected['target_csv']==goals()
           and expected['synthetic']==(kind!='R') and digest(canonical(expected).encode())==h,'wrong proof')
    source = parse_entry(read(root/'sources.json'))
    ensure(source['role']==role and source['run_id']==uid,'source identity')
    boot = list(map(parse_entry,read(base/'boot.jsonl').splitlines()))
    journal = list(map(parse_entry,read(root/'lifecycle.jsonl').splitlines()))
    ensure([r['status'] for r in boot]==['START','SUCCESS'] and
           all(r['name']==r['attempt_id']=='BOOT' for r in boot) and
           [r['status'] for r in journal]==['RUN_START']+['START','SUCCESS']*8+['RUN_SUCCESS']
           and boot[1]['completion_sha256']==journal[-1]['completion_sha256'],'Bad sequence')
    ensure(all(r['role']==role and r['run_id']==uid and r['provenance_sha256']==h
               for r in journal+boot),'Crossed publication')
    starts = journal[1:-1:2]
    ensure(len({s['attempt_id'] for s in starts})==8,'attempt UUID')
    ensure(accounting(starts,kind)==read(base/'attempts.csv'),'Wrong accounting')
    total = parse_entry(read(root/'result.json',journal[-1]['result_sha256']))
    ensure(set(total)==set(ALL),'Summary IDs')
    views = {}
    for name,start,end in zip(ALL,starts,journal[2:-1:2]):
        token = start['attempt_id']
        folder = 'id_'+name.encode().hex()+'_'+token
        ensure(len(token)==32 and bytes.fromhex(token).hex()==token and
               end['manifest']==folder+'/manifest.json','Manifest path')
        ensure(read(root/folder/'START.json')==packed(start),'Start changed')
        record = parse_entry(read(root/end['manifest'],end['manifest_sha256']))
        for row in (start,end,record):
            ensure(row['attempt_id']==token and row['name']==name and row['strategy']=='S6'
                   and row['run_id']==uid and row['provenance_sha256']==h,'Binding')
        ensure(expect(record['views'],name),'Missing view')
        items = {}
        for v,obj in record['views'].items():
            tables = {}
            for k,rc in obj['artifacts'].items():
                ensure(rc['path']==folder+'/'+v+'/'+k+'.parquet','Wrong table location')
                tables[k] = table(root,rc)
            if name==ALL[0] and v in VIEWS[:3]:
                ensure(set(STANDARD_FACTS)<=set(tables['positions']),'Missing standard inputs')
            items[v] = dict(tables=tables,metadata=obj['metadata'],metrics=obj['metrics'])
        validate(dict(views=items),name)
        ensure(canonical(total[name])==canonical({v:o['metrics'] for v,o in items.items()}),'Summary')
        views[name] = items
    screen = primary_screen(total[ALL[-1]]['primary'],total[ALL[0]][VIEWS[-1]],'S6')
    ensure(screen==total[ALL[-1]]['primary']['primary_screen'],'Primary')
    check = verify(root)
    ensure(check['attempts']==8 and check['saved_money_views']==11 and check['status']=='PASS','Financial view')
    return views


def analyse(budget,kind,role):
    """Seal a role before consulting either the other role or the comparison."""
    base = budget.root
    folder = base/'analysis'
    budget.mkdir(folder)
    budget.write(folder/'START.json',packed(dict(kind=kind,role=role)))
    try:
        views = saved(base,role,kind)
        if role=='author':
            from analiz131_author import analyse as reduce
        else:
            from analiz131_check import analyse as reduce
        out = reduce(views)
        ensure(set(out['tables'])==NAMES and out['schema']=='C131.analysis.v1','Analysis schema')
        records = {}
        for k,f in out['tables'].items():
            ensure(f.columns.is_unique and f.index.name is None and f.index.tolist()==list(range(len(f))),
                   'Unexpected analysis index: '+k)
            budget.settle('analysis','',k,len(f))
            data = f.to_parquet(index=False,engine='pyarrow',compression='zstd',compression_level=5)
            path = k+'.parquet'
            sha = budget.write(folder/path,data)
            records[k] = dict(rows=len(f),columns=list(f.columns),input_columns=list(f.columns),
                              dtypes=list(map(str,f.dtypes)),sha256=sha,path=path)
        before = binding(base)
        sha = budget.write(folder/'manifest.json',packed(dict(inputs=before,tables=records,
                         schema=out['schema'],status=out['status'],role=role,kind=kind)))
        contrasts = {p:budget.write(folder/(p+'.json'),packed(dict(p=p,predicate=PREDICATE,
                        inputs=before,manifest=sha))) for p in AGAINST}
        budget.write(folder/'SUCCESS.json',packed(dict(manifest=sha,contrasts=contrasts)))
    except BaseException as e:
        if not budget.stopped:
            budget.write(folder/'ERROR.json',packed(dict(error=type(e).__name__,reason=str(e))))
        raise

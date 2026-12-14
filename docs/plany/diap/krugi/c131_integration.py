"""Synthetic-only integration of isolated C131 evidence. No historical entrypoint."""
import json
from pathlib import Path
import tempfile

from c104_artifacts import canonical, verify, verify_table
from c131_stage import (STANDARD_FACTS, ALL, DESCRIPTOR, HERE, accounting, expect, goals, packed,
                        generate, validate, primary_screen, VIEWS)
from c131_budget import Budget, digest, checked_bytes, ensure, parse_entry


NAMES = set('flow loss hours night pair member cell joint daily risk trade amount match delta gate'.split())
AGAINST = ('REF118','BASE','LEFT','RIGHT','OLD','DAY')
PREDICATE = 'T,p; hours all; gate PRIMARY,TARGET,FULL T and T~p,DAYLEG T and p,PAIR T~p'


def read(path,sha=None):
    raw = checked_bytes(path)
    ensure(sha is None or digest(raw)==sha,'Artifact SHA')
    return raw


def table(root,record):
    path = root/record['path']
    ensure(root in path.parents and '..' not in path.parts,'Local table')
    read(path,record['sha256'])
    frame = verify_table(root,record)
    cols = record['input_columns']
    ensure(list(frame)==cols or ('position' in frame and list(frame)==
           [k for k in cols if k!='position']+['position'] and cols.count('position')==1),
           'Column order changed')
    return frame[cols]


def saved(base,role,kind):
    root = base/'selected'
    ensure(Budget.recover(base) is None,'Emergency publication')
    proof = parse_entry(read(root/'provenance.json'))
    uid,h = proof['run_id'],proof['provenance_sha256']
    expected = dict(synthetic=True,role=role,kind=kind,round='C131',ids=ALL,
                    descriptors_sha256=DESCRIPTOR,target_csv=goals())
    ensure(canonical(proof['provenance'])==canonical(expected) and
           digest(canonical(expected).encode())==h,'Wrong fixture')
    boot = list(map(parse_entry,read(base/'boot.jsonl').splitlines()))
    journal = list(map(parse_entry,read(root/'lifecycle.jsonl').splitlines()))
    ensure([r['status'] for r in boot]==['START','SUCCESS'] and
           all(r['name']==r['attempt_id']=='BOOT' for r in boot) and
           [r['status'] for r in journal]==['RUN_START']+['START','SUCCESS']*8+['RUN_SUCCESS']
           and boot[1]['completion_sha256']==journal[-1]['completion_sha256'],'Bad sequence')
    ensure(all(r['role']==role and r['run_id']==uid and r['provenance_sha256']==h
               for r in journal+boot),'Crossed publication')
    starts = journal[1:-1:2]
    ensure(accounting(starts)==read(base/'attempts.csv'),'Wrong accounting')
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


def binding(base):
    return {f:digest(read(base/f)) for f in ('attempts.csv','boot.jsonl',
            'selected/completion.json','selected/lifecycle.jsonl','selected/provenance.json')}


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


def read_analysis(base,kind,role):
    folder = base/'analysis'
    ensure(not (folder/'ERROR.json').exists() and parse_entry(read(folder/'START.json'))==
           dict(kind=kind,role=role),'Analysis state')
    end = parse_entry(read(folder/'SUCCESS.json'))
    manifest = parse_entry(read(folder/'manifest.json',end['manifest']))
    before = binding(base)
    ensure(manifest['inputs']==before and manifest['role']==role and manifest['kind']==kind
           and set(manifest['tables'])==NAMES and set(end['contrasts'])==set(AGAINST),'Bindings')
    for p in AGAINST:
        ensure(parse_entry(read(folder/(p+'.json'),end['contrasts'][p]))==
               dict(p=p,predicate=PREDICATE,inputs=before,manifest=end['manifest']),'Contrast')
    return dict(schema=manifest['schema'],status=manifest['status'],
                tables={k:table(folder,r) for k,r in manifest['tables'].items()})


def pair(kind,notify=None):
    from c131_compare import compare_views, compare_analysis
    ensure(kind in ('cash','positive'),'Synthetic only')
    folder = tempfile.mkdtemp(prefix='synthetic_C131_')
    if notify is not None:
        notify(dict(kind=kind,synthetic_root=folder))
    paths = {}
    report = {}
    for role in ('author','independent'):
        p = Path(folder).resolve()/role
        p.mkdir()
        paths[role] = p
        # Additional reservation for the second small synthetic publication.
        b = Budget(p, pending=2**30 if role=='author' else 0)
        try:
            generate(b,kind,role)
            analyse(b,kind,role)
        finally:
            if notify is not None:
                proof = {str(f.relative_to(p)):digest(checked_bytes(f)) for f in p.rglob('*') if f.is_file()}
                log = p/'selected/lifecycle.jsonl'
                events = [parse_entry(x) for x in read(log).splitlines()] if log.exists() else []
                notify(dict(role=role,kind=kind,events=events,files=proof,
                            logical=b.logical,charged=b.charged,observed=b.observed))
        report[role] = dict(logical=b.logical,charged=b.charged,observed=b.observed,
                            inputs=binding(p),analysis=digest(read(p/'analysis/SUCCESS.json')))
    report['books'] = compare_views(*(saved(p,r,kind) for r,p in paths.items()))
    report['tables'] = compare_analysis(*(read_analysis(p,kind,r) for r,p in paths.items()))
    return report

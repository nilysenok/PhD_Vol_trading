"""Saved-only validation of S5 control and REF. No trade or model callback."""
import re

import numpy as np
import pandas as pd

from ctrl05_run import VIEWS, check_transition
from r05_adapter import PAPERS, require
from r05_replay import EPS, parity
from r05_projection import pinned
from r05_nominal import KEYS
from wave05_store import (NAME, REF, PLAN, Budget, canonical, checked_bytes, digest, directory,
                          goals, packed, parse_entry, registry)
from c104_artifacts import verify, verify_table
from c105_rates import load_actions
from c118_compare import numeric
from c118_saved import verify_view

TABLES = ('positions dni trades rate best5_selected best5_ranking best5_reduced_days '
          'orders ledger decisions events evening crossings').split()+['c105_'+k for k in KEYS]


def validate(base, meta):
    require(Budget.recover(base) is None,'prior incomplete publication')
    require(checked_bytes(base/'probe.bin')==checked_bytes(base/'clone.bin')==bytes(range(256))*256,
            'probe readback')
    selected = base/'selected'
    doc = parse_entry(checked_bytes(selected/'provenance.json'))
    uid, h = doc['run_id'], doc['provenance_sha256']
    require(re.fullmatch('[a-f0-9]{32}',uid) and doc['provenance']==meta
            and h==digest(canonical(meta).encode()) and meta['target_csv']==goals(), 'proof')
    boot = list(map(parse_entry,checked_bytes(base/'boot.jsonl').splitlines()))
    journal = list(map(parse_entry,checked_bytes(selected/'lifecycle.jsonl').splitlines()))
    require([e['status'] for e in boot]==['START','SUCCESS']
            and [e['status'] for e in journal]==['RUN_START','START','SUCCESS','START','SUCCESS','RUN_SUCCESS']
            and all(e['run_id']==uid and e['role']==meta['role'] and e['provenance_sha256']==h
                    for e in boot+journal)
            and all(e['attempt_id']==e['name']=='BOOT' for e in boot)
            and boot[1]['completion_sha256']==journal[-1]['completion_sha256'],'lifecycle')
    starts = journal[1:5:2]
    require(tuple(s['name'] for s in starts)==PLAN and len({s['attempt_id'] for s in starts})==2
            and all(re.fullmatch('[a-f0-9]{32}',s['attempt_id']) for s in starts)
            and checked_bytes(base/'attempts.csv')==registry(starts,meta['mode']), 'CSV or order')
    source = parse_entry(checked_bytes(selected/'sources.json'))
    require(source['role']==meta['role'] and source['run_id']==uid,'source identity')
    provenance = dict(source['inputs'],target_csv=meta['target_csv'])
    metrics = parse_entry(checked_bytes(selected/'result.json'))
    require(set(metrics)==set(PLAN),'metrics identity')
    result = {}
    for start,last in zip(starts,journal[2:5:2]):
        name = start['name']
        sub = directory(start)
        require(start['strategy']=='S5' and checked_bytes(selected/sub/'START.json')==packed(start)
                and last['manifest']==sub+'/manifest.json','attempt paths')
        manifest = parse_entry(pinned(selected,last['manifest'],last['manifest_sha256']))
        require(all(start[k]==last[k]==manifest[k] for k in
                    ('name','strategy','attempt_id','run_id','provenance_sha256')), 'identity')
        expect = VIEWS if name==NAME else ('primary',)
        require(set(manifest['views'])==set(metrics[name])==set(expect),'books')
        for tag, view in manifest['views'].items():
            records = view['artifacts']
            require(all(k.isidentifier() and item['path']==f'{sub}/{tag}/{k}.parquet'
                        and item['columns']==item['input_columns'] for k,item in records.items())
                    and canonical(view['metrics'])==canonical(metrics[name][tag]), 'view binding')
            verify_view(selected,provenance,manifest,tag,view,load_actions())
        result[name] = manifest['views']
    check = verify(selected)
    require(check['status']=='PASS' and check['attempts']==2 and check['saved_money_views']==5
            and check['failed_attempts']==0,'readback')
    return result, source, check


def load(base, view):
    return {k:verify_table(base/'selected',record) for k,record in view['artifacts'].items()}


def same_sign(x,y):
    if isinstance(x,dict):
        require(isinstance(y,dict) and set(x)==set(y),'metrics')
        for k in x:
            same_sign(x[k],y[k])
    elif isinstance(x,(int,float)) and np.isfinite(x):
        require(np.sign(x)==np.sign(y),'sign mismatch')


def controls(folders, results):
    sides = []
    for root,role in zip(folders,results):
        side = {tag:(load(root,view),view['metrics']) for tag,view in role[NAME].items()}
        sides.append(side)
    transfer = check_transition(sides[0])
    require(check_transition(sides[1])==transfer,'control transfer')
    peak = 0.
    totals = {}
    for tag in VIEWS:
        (a,m),(b,n) = [side[tag] for side in sides]
        numeric(m,n,tag)
        same_sign(m,n)
        require(set(a)==set(b),'control inventory')
        for k in a:
            x,y = a[k],b[k]
            if k=='events':
                require(x.empty and y.empty,'unavailable signals')
                continue
            columns = set(x)
            if k=='ledger':
                columns.remove('reason')
            require(columns<=set(y) and len(x)==len(y),'control schema')
            for col in columns:
                if col in ('net','eksp','rezultat','komissiya','fee','oborot'):
                    u,v = x[col].to_numpy(float),y[col].to_numpy(float)
                    np.testing.assert_array_equal(np.sign(u),np.sign(v))
                    np.testing.assert_allclose(u,v,atol=EPS,rtol=0.)
                    peak = max(peak,float(np.max(abs(u-v),initial=0.)))
                else:
                    pd.testing.assert_series_equal(x[col],y[col],check_dtype=False,check_exact=True,
                                                   obj=tag+'.'+k+'.'+col)
        totals[tag] = dict(trades=len(a['trades']), transitions=len(a['ledger']),
                           removed=len(a['best5_selected']),positions=len(a['positions']))
    return dict(views=totals, maximum=peak, transfer=transfer)


def reference(base, old, view, source, original=None):
    """Only invoked after BOTH complete publications. The old manifest is already bound to the input proof."""
    key = source['reference']
    prior = parse_entry(pinned(old,key['manifest'],key['sha256']))
    require(prior['name']==REF and prior['strategy']=='S5'
            and key['manifest']==directory(prior)+'/manifest.json','REF identity')
    old_view = prior['views']['primary']
    expected = {k:v for k,v in old_view['metrics'].items() if k!='primary_screen'}
    numeric(expected,view['metrics'],REF)
    same_sign(expected,view['metrics'])
    for k in ('rate_view_id','rate_view_proof','rate_evidence_schema','input_arrays',
              'input_bar_inventory','source_digest','policy_years','offset'):
        require(canonical(old_view['metadata'][k])==canonical(view['metadata'][k]), 'metadata '+k)
    confirmed = {}
    for k in TABLES:
        frame = verify_table(base/'selected',view['artifacts'][k])
        rec = old_view['artifacts'][k]
        require(rec['path']==directory(prior)+'/primary/'+k+'.parquet'
                and type(rec['rows']) is int and rec['rows']==len(frame)
                and list(frame)==rec['columns'] and list(map(str,frame.dtypes))==rec['dtypes'],
                'reference schema '+k)
        blob = frame.to_parquet(index=False)
        require(digest(blob)==rec['sha256'],'reference bytes '+k)
        if original is not None:
            require(blob==pinned(original,rec['path'],rec['sha256']),'synthetic writer '+k)
        confirmed[k] = digest(blob)
    return confirmed


def evening(tables):
    positions,orders = tables['positions'],tables['orders']
    horizon = positions.vremya.max()+pd.Timedelta(minutes=10)
    buys = 0
    for p,items in orders.groupby('ticker'):
        b = positions.loc[positions.ticker==p].reset_index(drop=True)
        ts = pd.DatetimeIndex(b.vremya)
        for t in items.itertuples():
            d = ts[t.bar].normalize()
            require(ts[t.bar]==d+pd.Timedelta(minutes=1060),'signal')
            j = int(ts.searchsorted(d+pd.Timedelta(minutes=1100)))
            end = d+pd.Timedelta(minutes=1140)
            if j==len(ts) or ts[j]>=end:
                j,status = -1,'pending' if horizon<end else 'expired'
            else:
                status = 'div' if b.zapret_div.iat[j] else 'filled'
            require(t.open_bar==j and t.status==status,'first own open')
            buys += int(status=='filled')
    require(buys==len(tables['trades']),'buy count')
    return dict(buys=buys,orders=len(orders),events=len(tables['events']))


def compare(folders, meta, references, originals):
    data = [validate(f,m) for f,m in zip(folders,meta)]
    results,inputs,checks = zip(*data)
    require(inputs[0]['inputs']==inputs[1]['inputs'] and inputs[0]['run_id']!=inputs[1]['run_id'],
            'different input or same run')
    ctrl = controls(folders,results)
    matches,books = {},[]
    for root, old, result, source, writer in zip(folders,references,results,inputs,originals):
        v = result[REF]['primary']
        matches[source['role']] = reference(root,old,v,source,writer)
        tables = load(root,v)
        books.append((tables,v['metrics'],source['inputs']))
    same_sign(books[0][1],books[1][1])
    for key in ('dni','trades','best5_ranking','best5_reduced_days','best5_selected'):
        x,y = books[0][0][key],books[1][0][key]
        for col in ('net','rezultat'):
            if col in x:
                np.testing.assert_array_equal(np.sign(x[col].to_numpy(float)),np.sign(y[col].to_numpy(float)))
    match = parity(*books)
    counts = evening(books[0][0])
    require(counts==evening(books[1][0]),'execution mismatch')
    return dict(ctrl=ctrl,ref=dict(match,**counts), hashes=matches,
                runs=[c['run_id'] for c in checks])

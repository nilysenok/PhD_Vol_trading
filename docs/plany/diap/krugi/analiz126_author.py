"""One saved-only reading of C126. Compare signals before and after the availability check."""
import argparse
import json
import os
from pathlib import Path
import pandas as pd
import retro_books as rb
from retro_pairs import compare
from retro_books import check, match, input_frame, sha, BEGIN, END
from analiz124_author import describe, counts

from analiz126_rights import split, synchronous, addition_cost, index_rights

MATCH = ('AGE','SELL','LAG','PRICEUP','PRICEDOWN','OLDUP','OLDDOWN','OLDLAG')
EXPECTED = [k+'-S'+s for k in ('CTRL','REF118',*MATCH) for s in '56']+[
    f'S{s}-{n}' for s in '56' for n in '123']


def table_set(root,view,ctrl,hashes):
    names = ['positions','dni','rate','best5_selected','trades']
    if not ctrl:
        names += ['orders','evening','ledger','decisions','events']
    out = {}
    for k in names:
        rec = view['artifacts'][k]
        hashes[rec['path']] = rec['sha256']
        out[k] = input_frame(root,rec)
    for k in ('vhod','vyhod'):
        out['trades'][k] = pd.to_datetime(out['trades'][k])
    return out


def counters(t):
    out = {}
    for key,clock,field in [('ledger','timestamp','reason'),('decisions','decision_time','reason'),
                            ('orders',None,'status'),('evening','day','reason')]:
        b = t[key]
        out[key] = {}
        if b.empty:
            continue
        dates = b[clock] if clock else b.source_id.map(t['events'].set_index('source_id').signal_date)
        check(dates.notna().all(),'source date')
        values = b[dates.between(BEGIN,END+pd.Timedelta(days=1),inclusive='left')]
        result = values.groupby([dates.dt.year,field]).size()
        out[key] = {str(y)+'/'+k:int(n) for (y,k),n in result.items()}
    return out


def labels(k):
    group = (('AGE','OLDUP','PRICEUP'),('SELL','OLDDOWN','PRICEDOWN'),('LAG','OLDLAG'))[int(k[-1])-1]
    return [v+'-'+k[:2] for v in ('REF118',*group)]


def effects(k,money,signals,records):
    ref,matched,*others = labels(k)
    centre,control = signals[k],signals[matched]
    check(centre.keys()<=control.keys(),'nested raw opportunities')
    for key in labels(k):
        check({p for p,v in signals[key].items() if v[0]=='base'}==signals[ref].keys(),'base coverage')
    added = records[k].keys()-signals[ref].keys()
    check(len(added)==money[k][0],'additional purchases')
    contrasts = {}
    for key in others:
        diff = (records[k].keys()-signals[key].keys())|(records[key].keys()-centre.keys())
        contrasts[key] = counts(diff)
    splits = {j:split(k,j,signals,records) for j in labels(k)}
    return dict(n1=counts(added),n2=counts(records[matched].keys()-centre.keys()),
                n3=contrasts,new=money[k],split=splits)


def judge(k,b,e,m):
    a = b[k]
    checks = dict(nonempty=all(b[j]['tr']>0 for j in [k]+labels(k)),
                  X=a['X']>rb.TOL,K=a['K']>rb.TOL,new_net=e['new'][1]>rb.TOL,new_K=e['new'][5]>rb.TOL)
    for j in labels(k):
        for field in ('X','K'):
            checks['vs_'+field+'_'+j] = a[field]>b[j][field]+rb.TOL
    if k.endswith('-3'):
        checks['sync_dd'] = a['sync_dd']>=b['REF118-'+k[:2]]['sync_dd']-rb.TOL
    groups = [e['n1'],e['n2'],*e['n3'].values()]
    supported = all(x>=y for group in groups for x,y in zip(group,[20,5,20,5]))
    status = 'INCONCLUSIVE' if not supported else 'PASS' if all(checks.values()) else 'FAIL'
    return dict(status=status,criteria=checks,primary=m[k]['primary_screen'],supported=supported,
                eligible=status=='PASS' and all(m[k]['primary_screen'].values()))


def inventory(root,hashes):
    views,metrics = {},{}
    prov = rb.read(root/'provenance.json')
    check(prov['provenance']['role']=='author' and prov['provenance']['round']=='C126','wrong archive')
    for p in (Path(__file__),rb.HERE/'analiz126_rights.py',rb.HERE.parent/'zadaniya/ANALIZ_C126.md',rb.HERE/'retro_pairs.py',rb.HERE/'retro_books.py',rb.HERE/'analiz124_author.py',
              rb.HERE.parent/'kartochki/C126.md',rb.HERE.parent/'kartochki/ANALIZ_C126.md'):
        hashes[p.name] = sha(p)
    hashes['provenance.json'] = sha(root/'provenance.json')
    event_path = root/'lifecycle.jsonl'
    hashes['lifecycle.jsonl'] = sha(event_path)
    for line in event_path.read_text().splitlines():
        item = json.loads(line)
        if item['status']!='SUCCESS':
            continue
        path = root/item['manifest']
        check(sha(path)==item['manifest_sha256'],'manifest')
        hashes[item['manifest']] = item['manifest_sha256']
        record = rb.read(path)
        key = item['name'].removeprefix('C126:')
        check(record['name']==item['name'] and key not in views,'record')
        views[key] = record['views']['normalized_cut_fullraw' if key.startswith('CTRL') else 'primary']
        metrics[key] = views[key]['metrics']
    check(list(views)==EXPECTED,'fixed 26')
    return views,metrics


def analyze(root):
    hashes,books,details,rows,signals,records,money = {},{},{},{},{},{},{}
    views,metrics = inventory(root,hashes)
    price = input_frame(root,views['REF118-S5']['artifacts']['positions'],['ticker','vremya','close'])
    regime = rb.regime(price)
    for k in EXPECTED:
        ctrl = k.startswith('CTRL')
        tables = table_set(root,views[k],ctrl,hashes)
        books[k],details[k],rows[k],deals = describe(tables,metrics[k],regime)
        details[k]['sync_parts'] = synchronous(tables['dni'],details[k]['daily'])
        if not ctrl:
            details[k]['counts'] = counters(tables)
            signals[k] = index_rights(tables,k.startswith('REF118'),details[k],deals)
            records[k] = {r.Index:r for r in rows[k].itertuples()}
            if k in EXPECTED[-6:]:
                keys = {p for p in records[k] if signals[k][p][0]=='extra'}
                money[k] = addition_cost(tables,deals,keys)
    results,gate,pairs = {},{},{}
    for k in EXPECTED[-6:]:
        s = k[:2]
        details[k]['gate'] = rb.gates(metrics[k],metrics['CTRL-'+s],s)
        e = results[k] = effects(k,money,signals,records)
        gate[k] = judge(k,books,e,metrics)
        for label in ['CTRL-'+s]+labels(k):
            pairs[k+'/'+label] = compare(rows[k].add_prefix('a_'),rows[label].add_prefix('b_'))
    return dict(books=books,effects=results,gate=gate,pairs=pairs,details=details,hashes=hashes)


def run(out,root):
    out.mkdir(exist_ok=False)
    with (out/'journal.jsonl').open('x') as stream:
        def log(status,**record):
            print(json.dumps(dict(status=status,**record)),file=stream,flush=True)
            os.fsync(stream.fileno())
        log('START',source=str(root),code=sha(Path(__file__)))
        try:
            result = analyze(root)
            path = out/'analysis.json'
            path.write_text(json.dumps(result,sort_keys=True,allow_nan=False))
            log('SUCCESS',sha256=sha(path))
        except BaseException as e:
            log('ERROR',error=str(e))
            raise


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    arg = parser.parse_args()
    run(arg.out,rb.RUN/'diap_c126_author_01'/'selected')

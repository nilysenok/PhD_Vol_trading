"""One saved-only reading of C130. Compare volume groups, entry times and books."""
import argparse
import json
import os
from pathlib import Path
import pandas as pd
import retro_books as rb
from retro_pairs import compare
from retro_books import check, match, input_frame, sha, BEGIN, END
from analiz124_author import describe, counts

from analiz126_rights import synchronous
from analiz130_semantics import inspect, effects, LABELS

EXPECTED = ['CTRL-S5','CTRL-S6','REF118-S5','REF118-S6','HOME-S5','PRICE-S5','SIZE-S5',
            'TOTAL-S5','UP-S6','ORDER-S6','BIG-S6','COUNT-S6','DISCOUNT-S6','MAJ-S6',*LABELS]


def table_set(root,view,ctrl,hashes):
    names = ['positions','dni','rate','best5_selected','trades']
    if not ctrl:
        names += ['orders','evening','ledger','decisions','events']
    if 'audit' in view['artifacts']:
        names.append('audit')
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


def judge(k,b,e,m,data):
    a = b[k]
    ref = 'REF118-'+k[:2]
    checks = dict(nonempty=all(b[j]['tr']>0 for j in [k]+LABELS[k]),
                  X=a['X']>rb.TOL,K=a['K']>rb.TOL,sync_dd=a['sync_dd']-b[ref]['sync_dd']>=-rb.TOL)
    for j in LABELS[k]:
        for field in ('X','K'):
            checks['vs_'+field+'_'+j] = a[field]-b[j][field]>rb.TOL
        if k.startswith('S5') and j in (ref,'HOME-S5'):
            for tag,key in [('dd','prosadka_pct'),('days','dolya_pribylnyh_dnej_pct')]:
                checks[tag+'_'+j] = m[k][key]-m[j][key]>rb.TOL
    if k=='S6-2':
        checks['dd_DISCOUNT-S6'] = m[k]['prosadka_pct']-m['DISCOUNT-S6']['prosadka_pct']>=-rb.TOL
    if k.startswith('S6'):
        def day(j):
            return [r for r in data[j]['records'].values() if r[0]=='d']
        for field,i in [('net',2),('X',4),('K',3)]:
            v = sum(r[i] for r in day(k))
            checks['day_'+field] = v>rb.TOL
            for j in LABELS[k]:
                if j!=ref and field!='net':
                    checks['day_nonempty_'+j] = bool(day(j))
                    checks['day_vs_'+field+'_'+j] = v-sum(r[i] for r in day(j))>rb.TOL
    groups = [counts([(t,pd.Timestamp(d)) for t,d in rows]) for j,rows in e['support'].items()]
    supported = all(x>=y for group in groups for x,y in zip(group,[20,5,20,5]))
    status = 'INCONCLUSIVE' if not supported else 'PASS' if all(checks.values()) else 'FAIL'
    return dict(status=status,criteria=checks,primary=m[k]['primary_screen'],supported=supported,
                eligible=status=='PASS' and all(m[k]['primary_screen'].values()))


def inventory(root,hashes):
    views,metrics = {},{}
    prov = rb.read(root/'provenance.json')
    check(prov['provenance']['role']=='author' and prov['provenance']['round']=='C130','wrong archive')
    for p in (Path(__file__),rb.HERE/'analiz130_semantics.py',rb.HERE/'analiz126_rights.py',rb.HERE.parent/'zadaniya/ANALIZ_C130.md',rb.HERE/'retro_pairs.py',rb.HERE/'retro_books.py',rb.HERE/'analiz124_author.py',
              rb.HERE.parent/'kartochki/C130.md',rb.HERE.parent/'kartochki/ANALIZ_C130.md'):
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
        key = item['name'].removeprefix('C130:')
        check(record['name']==item['name'] and key not in views,'record')
        views[key] = record['views']['normalized_cut_fullraw' if key.startswith('CTRL') else 'primary']
        metrics[key] = views[key]['metrics']
    check(list(views)==EXPECTED,'fixed 17')
    return views,metrics


def analyze(root):
    hashes,books,details,rows,data = {},{},{},{},{}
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
            data[k] = inspect(tables,deals,k,details[k])
    results,gate,pairs = {},{},{}
    for k in LABELS:
        s = k[:2]
        details[k]['gate'] = rb.gates(metrics[k],metrics['CTRL-'+s],s)
        e = results[k] = effects(k,data)
        gate[k] = judge(k,books,e,metrics,data)
        for label in ['CTRL-'+s]+LABELS[k]:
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
    run(arg.out,rb.RUN/'diap_c130_author_01'/'selected')

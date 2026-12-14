"""One saved-only reading of C125. Compare signals before and after the availability check."""
import argparse
import json
import os
from pathlib import Path
import pandas as pd
import retro_books as rb
from retro_pairs import compare
from retro_books import check, match, input_frame, sha, BEGIN, END
from analiz124_author import describe, counts

MATCH = ('RECLAIM','GAPUP','OPENFLOW')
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


def comparison(k):
    return MATCH[int(k[-1])-1]+'-'+k[:2]


def effects(k,events,rows):
    base = 'REF118-'+k[:2]
    control = comparison(k)
    a = set(rows[k].index)
    extra = a-set(rows[base].index)
    missed = set(rows[control].index)-a
    fresh = extra-events[base]
    direct = missed-events[k]
    check(a<=events[k] and set(rows[base].index)<=events[base] and
          set(rows[control].index)<=events[control],'entry signals')
    result = dict(n1=counts(a),n2=counts(missed),n3=counts(extra),n4=counts(fresh))
    for label,subset,source in [('raw_new',fresh,k),('blocked_ref',extra-fresh,k),
            ('direct',direct,control),('indirect',missed-direct,control)]:
        result[label] = len(subset)
        result[label+'_net'] = float(rows[source].loc[rows[source].index.isin(subset),'net'].sum()) if subset else 0.
    return result


def judge(k,b,e,m):
    control = comparison(k)
    a,r = b[k],b[control]
    checks = dict(nonempty=a['tr']>0 and r['tr']>0,X=a['X']>rb.TOL,K=a['K']>rb.TOL,
                  vs_X=a['X']>r['X']+rb.TOL,vs_K=a['K']>r['K']+rb.TOL)
    if k[-1]=='3':
        checks['DD'] = abs(m[k]['prosadka_pct'])<abs(m[control]['prosadka_pct'])-rb.TOL
    supported = all(x>=y for key in ('n1','n2','n3') for x,y in zip(e[key],[20,5,20,5]))
    status = 'INCONCLUSIVE' if not supported else 'PASS' if all(checks.values()) else 'FAIL'
    return dict(status=status,criteria=checks,primary=m[k]['primary_screen'],supported=supported,
                eligible=status=='PASS' and all(m[k]['primary_screen'].values()))


def inventory(root,hashes):
    views,metrics = {},{}
    prov = rb.read(root/'provenance.json')
    check(prov['provenance']['role']=='author' and prov['provenance']['round']=='C125','wrong archive')
    for p in (Path(__file__),rb.HERE/'retro_pairs.py',rb.HERE/'retro_books.py',rb.HERE/'analiz124_author.py',
              rb.HERE.parent/'kartochki/C125.md',rb.HERE.parent/'kartochki/ANALIZ_C125.md'):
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
        key = item['name'].removeprefix('C125:')
        check(record['name']==item['name'] and key not in views,'record')
        views[key] = record['views']['normalized_cut_fullraw' if key.startswith('CTRL') else 'primary']
        metrics[key] = views[key]['metrics']
    check(list(views)==EXPECTED,'fixed 16')
    return views,metrics


def analyze(root):
    hashes,books,details,rows,events = {},{},{},{},{}
    views,metrics = inventory(root,hashes)
    price = input_frame(root,views['REF118-S5']['artifacts']['positions'],['ticker','vremya','close'])
    regime = rb.regime(price)
    for key in EXPECTED:
        ctrl = key.startswith('CTRL')
        tables = table_set(root,views[key],ctrl,hashes)
        books[key],details[key],rows[key],_ = describe(tables,metrics[key],regime)
        if not ctrl:
            details[key]['counts'] = counters(tables)
            events[key] = {(r.ticker,r.signal_date) for r in tables['events'].itertuples() if r.signal_date.year>=2015}
    results,gate,pairs = {},{},{}
    for k in EXPECTED[-6:]:
        s = k[:2]
        details[k]['gate'] = rb.gates(metrics[k],metrics['CTRL-'+s],s)
        e = results[k] = effects(k,events,rows)
        gate[k] = judge(k,books,e,metrics)
        for label in ('CTRL','REF118',comparison(k).split('-')[0]):
            pairs[k+'/'+label] = compare(rows[k].add_prefix('a_'),rows[label+'-'+s].add_prefix('b_'))
        match(e['raw_new_net']+e['blocked_ref_net'],pairs[k+'/REF118']['candidate']['a'],'ref partition')
        match(e['direct_net']+e['indirect_net'],pairs[k+'/'+label]['control']['b'],'control partition')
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
    run(arg.out,rb.RUN/'diap_c125_author_01'/'selected')

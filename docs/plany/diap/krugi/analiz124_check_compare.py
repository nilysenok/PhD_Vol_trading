"""Cross-check only already published C124 reports (no book or market readers)."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

state = Path(__file__).resolve().parents[1]/'state'
digests = {}
result = {}
errors = []
size_bridge = {}


def read(name):
    raw = (state/name).read_bytes()
    digests[name] = sha256(raw).hexdigest()
    return json.loads(raw)


def compare(where, a, b, optional=False):
    if isinstance(a, dict):
        for k in sorted(a.keys()|b.keys()):
            if (k not in a or k not in b) and not optional:
                errors.append(where+'/'+k+' missing')
            else:
                compare(where+'/'+k,a.get(k,0.),b.get(k,0.),k in ('clock','duration','regime','exposed'))
        return
    if isinstance(a, list):
        if len(a) != len(b):
            errors.append(where+' unequal length')
        for i,(l,r) in enumerate(zip(a,b)):
            compare(where+'/'+str(i),l,r)
        return
    group = result.setdefault(where.split('/')[0],dict(count=0,max_abs=0.))
    group['count'] += 1
    if isinstance(a,float) or isinstance(b,float):
        delta = abs(a-b)
        if delta > group['max_abs']:
            group.update(max_abs=delta,field=where)
        if delta <= 2e-12:
            return
    elif a == b and type(a) is type(b):
        return
    errors.append((where,a,b))


own = read('analiz124_check_02.json')
detail = read('analiz124_check_02_details.json')
other = read('analiz124_author_01/analysis.json')
for k in ('books','effects'):
    compare(k, own[k], other[k])
pairs, gates = {}, {}
for k,v in detail['comparisons'].items():
    for ref,groups in v['pairs'].items():
        pairs[k+'/'+ref.split('-')[0]] = groups
    keys = dict(K='rest', DD='dd', early='active', standalone='early', vs_ref='excess',
                vs_diagnostic={'1':'peers','2':'neutral','3':'unconditional'}[k[-1]],
                nonempty='nonempty', replaced='replacement')
    gates[k] = dict(criteria={keys[f]:b for f,b in v['economic'].items()}, primary=v['primary'],
                    eligible=v['status']=='PASS' and all(v['primary'].values()),status=v['status'])
compare('gate',gates,other['gate'])
compare('pairs',pairs,other['pairs'])
for k,row in detail['details'].items():
    saved = other['details'][k]
    if 'reasons' in row:
        counts = {name:{} for name in ('decisions','ledger','orders','probes')}
        for year,reasons in row['reasons'].items():
            for field,items in reasons.items():
                counts[field].update({year+'/'+key:n for key,n in items.items()})
        compare('reasons/'+k,counts,saved['counts'])
    daily = saved['daily']
    for field in ('net','entries','fees','turnover','worst','worst_date','positive','sync_days','sync_loss'):
        compare('daily/'+k+'/'+field,row[field],daily[field])
    for field,key in [('negative','loss'),('losing_sync','negative_sync'),('carry_cost','cost')]:
        compare('daily/'+k+'/'+field,row[key],daily[field])
    for t,dd in row['drawdowns'].items():
        d = daily['drawdowns'][t]
        compare('DD/'+k+'/'+t,dd,dict(start=d['start'],end=d['end'],dd=d['dd'],sync_dd=d['sync']))
    compare('bar_net/'+k,row['bar_net'],saved['bars']['hours']['net'],True)
    # Author retro_books.bar_sums counts max(previous,x), own counts x.
    # With binary sizes and flat start, the exact difference is the exit count.
    sizes = row['sizes']
    exits = row['turnover'] - row['entries']
    if sizes['partial'] != 0 or exits != row['entries']:
        raise ValueError('binary complete campaigns required for size check')
    if 'reasons' in row:
        logged = sum(n for year in row['reasons'].values()
                     for route,n in year.get('ledger',{}).items() if not route.endswith('/entry'))
        if exits != logged:
            raise ValueError('exit count')
    size_bridge[k] = dict(after_open=sizes['full'], exits=exits,
                          either_side=saved['bars']['exposed']['full'])
    if saved['bars']['exposed']['full'] != sizes['full']+exits:
        raise ValueError('exact full-size bar count')
    compare('size/'+k,dict(full=sizes['full']+exits,partial=0),saved['bars']['exposed'],True)
    compare('W5/'+k,row['top5'],saved['trades']['top5'])
    if k in gates:
        m = saved['gate']['metrics']
        compare('metrics/'+k,{f:row['metrics'][f] for f in m},m)
print(result, len(errors),errors[:8])
if errors:
    raise ValueError('published discrepancy')
audit = dict(status='PASS',utc=datetime.now(timezone.utc).isoformat(),fields=result,inputs=digests,size_bridge=size_bridge,
             checker_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
with (state/'analiz124_check_02_compare.json').open('x') as out:
    print(json.dumps(audit,sort_keys=True,indent=2),file=out)

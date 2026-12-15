"""Whitelisted R15A input and independently frozen R16 output. No import I/O."""
import csv
import gzip
import hashlib
import itertools
import json
import struct
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from kernel import METHODS, MENUS, produce

HERE = Path(__file__).resolve().parent
G006 = HERE.parent.parent
OLD = G006 / 'reserve' / 'r15a' / 'out'
KEY = ('branch', 'block', 'h', 'ticker', 'date')
HASHES = {
 'forecasts':'46cc20b219a9f353f1b7d3e288310f824a4f93a259b4b618ec62733960d3c3b9',
 'mu':'f39c9c329818507e317f6c68d1934bdcd763f38342e2232bee477adf6c740bcb',
 'codes':'d6fe4de71847e08434bc007d9aaa42c5deee792dd6d0350785432ba7cc74289e',
 'labels':'797695d4b31f0b47522c2ec61d95509fdf50d278b62076aa341942e46f249c70',
 'by_block':'dcc0c574ca6d8ec1b2544f0882e8f0e9ce0b965aff8eda97aa803893dab209e9',
 'frozen':'df8a6ecd07b2b71ab29286531515f71c2751910aaa826d0ce469138effc3d489',
 'manifest':'bcf7449a5910ad9f3a7db93167c6e311c3d887aa13ec6b08d79edc92a5459300',
 'R15A_EARLY_LEDGER':'701c45b9835801793d0ae74a391bbe5a873a48ae6a099a2d06d003fd50f342bb'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def read_old(name, stage):
    if name not in HASHES or name == 'labels' and stage < 1:
        raise PermissionError('input not available at this stage')
    if name == 'R15A_EARLY_LEDGER' and stage < 2:
        raise PermissionError('old metrics before own results')
    path = OLD / (name + '.csv.gz')
    if digest(path) != HASHES[name]:
        raise ValueError('SHA mismatch: ' + name)
    with gzip.open(path, 'rt', newline='') as f:
        yield from csv.DictReader(f)


def key(row):
    return tuple(row[k] for k in KEY)


def bounds(branch, block):
    if branch not in ('E2016', 'E2018'):
        raise ValueError('unapproved branch')
    end = int(branch[1:])
    if block == str(end):
        return date(end,1,1), date(end+1,1,1)
    if len(block) != 6 or block[4] != 'Q':
        raise ValueError('unknown block')
    year, q = int(block[:4]), int(block[-1])
    if not 2015 <= year < end or q not in (1,2,3,4):
        raise ValueError('unapproved block')
    return date(year,3*q-2,1), date(year+1,1,1) if q == 4 else date(year,3*q+1,1)


def check_key(k):
    branch, block, h, ticker, day = k
    a, b = bounds(branch, block)
    if h != '22' or not ticker or not a <= date.fromisoformat(day) < b:
        raise ValueError('invalid query key')


def dump_rows(path, rows):
    if path.exists():
        raise FileExistsError(path)
    with path.open('xb') as raw:
        with gzip.GzipFile(fileobj=raw, filename='', mode='wb', mtime=0) as zipped:
            for row in rows:
                zipped.write((json.dumps(row, sort_keys=True, separators=(',',':'))+'\n').encode())


def load_rows(path):
    with gzip.open(path, 'rt') as f:
        for line in f:
            yield json.loads(line)


def freeze(out):
    if out.exists():
        raise FileExistsError(out)
    out.mkdir()
    count, seen, per_block = 0, set(), Counter()
    frozen, schema = defaultdict(hashlib.sha256), defaultdict(hashlib.sha256)
    repeat, prefix_rows = {}, defaultdict(list)
    def rows():
        nonlocal count
        source = [read_old(n,0) for n in ('forecasts','mu','codes')]
        for f,m,c in itertools.zip_longest(*source):
            if None in (f,m,c) or not key(f) == key(m) == key(c):
                raise ValueError('source key/order mismatch')
            k = key(f)
            check_key(k)
            if k in seen:
                raise ValueError('duplicate query')
            seen.add(k)
            count += 1
            per_block[k[:2]] += 1
            e = tuple(float(f[x]) for x in ('E5','E22','E63'))
            means = {r:float(m[r]) for r in METHODS}
            active = {r:bool(int(c['active'+r])) for r in METHODS}
            global_active = bool(int(c['active']))
            predictions,codes = produce(e,means,global_active,active)
            for r in METHODS:
                if predictions['M0'][r] != float(f[r]):
                    raise ValueError('M0 forecast mismatch')
                normalized = codes['M0'][r].removeprefix('E')
                if normalized != c[r]:
                    raise ValueError('M0 code mismatch')
            row = dict(k=k,e=e,mu=means,active=active,global_active=global_active,
                       pred=predictions,code=codes)
            if k[1].startswith('2015'):
                rk = k[1:]
                without_branch = {**row,'k':k[1:]}
                text = json.dumps(without_branch, sort_keys=True)
                if rk in repeat and repeat[rk] != text:
                    raise ValueError('repeated quarter mismatch')
                repeat[rk] = text
            prefix_rows[k[:2]].append(row)
            for menu in MENUS[1:]:
                for r in METHODS:
                    fk = k[:2] + (menu,r)
                    frozen[fk].update(struct.pack('<d',predictions[menu][r]))
                    schema[fk].update(json.dumps(k,separators=(',',':')).encode()+b'\n')
            yield row
    dump_rows(out/'predictions.jsonl.gz',rows())
    if count != 25650 or len(per_block) != 18:
        raise ValueError('query volume mismatch')
    for r in read_old('by_block',0):
        if r['file'] in ('forecasts','mu','codes'):
            if int(r['rows']) != per_block[r['branch'],r['block']]:
                raise ValueError('block volume mismatch')
    for name in ('frozen','manifest'):
        for r in read_old(name,0):
            field = 'file' if name == 'frozen' else 'path'
            known = {n+'.csv.gz':n for n in HASHES}
            base = Path(r[field]).name
            if base in known and r['sha'] != HASHES[known[base]]:
                raise ValueError('metadata digest mismatch')
    checks=[]
    for block, queries in prefix_rows.items():
        for day in (min(q['k'][-1] for q in queries),max(q['k'][-1] for q in queries)):
            prefix=[q for q in queries if q['k'][-1]<=day]
            for row in prefix:
                if row['k'][-1] == day:
                    f,c=produce(row['e'],row['mu'],row['global_active'],row['active'])
                    if (f,c)!=(row['pred'],row['code']):
                        raise ValueError('physical prefix mismatch')
            checks.append(dict(branch=block[0],block=block[1],day=day,rows=len(prefix),passed=True))
    dump_rows(out/'prefix_checks.jsonl.gz',checks)
    hashes=[dict(branch=k[0],block=k[1],menu=k[2],method=k[3],rows=per_block[k[:2]],
                 sha256=h.hexdigest(),schema_sha256=schema[k].hexdigest()) for k,h in frozen.items()]
    dump_rows(out/'frozen.jsonl.gz',hashes)
    (out/'LOCK.json').write_text(json.dumps(dict(rows=count,values=count*15,
          predictions_sha256=digest(out/'predictions.jsonl.gz'),frozen_sha256=digest(out/'frozen.jsonl.gz')),sort_keys=True))
    return hashes

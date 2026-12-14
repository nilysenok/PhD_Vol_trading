"""Fixed R revision. Only signed net aggregates from the preregistered publications."""
import hashlib
import json
import math
import os
from fractions import Fraction
from pathlib import Path
from stat import S_ISREG

ROOT = Path(__file__).resolve().parents[1]
OUT = 'state/revision_stats_author_01'
INDEX = 'state/revision_index_author_02/index.json'
LOCK = '72b5d8004e459c1d4070ae3f70cfb7eeafd3ef99618010ec68b6e792c40e8661'
CARD = 'kartochki/REVISION_STATS.md'
CARD_SHA = '33d952ad768bf0ad0b44bf3d3404a72a16bb69ac25fe6274eb36c03d53ba75d0'
Y = [str(i) for i in range(2015, 2022)]
P = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
EARLY = (*range(100, 108), 110, *range(112, 122))
LATE = (124, 125, 126, 128)
SIX = [f'S{s}-{i}' for s in (5, 6) for i in (1, 2, 3)]
REF = ['REF118-S5', 'REF118-S6']
N = 9459+11075
M = 156
TOL = 2e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def unique(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result), 'duplicate JSON key')
    return result


def verified(root, relative, expected):
    directory = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    fd = os.open(root, directory)
    try:
        parts = relative.split('/')
        for segment in parts[:-1]:
            child = os.open(segment, directory, dir_fd=fd)
            os.close(fd)
            fd = child
        with os.fdopen(os.open(parts[-1], os.O_NOFOLLOW | os.O_RDONLY | os.O_NONBLOCK,
                               dir_fd=fd), 'rb') as stream:
            meta = os.fstat(stream.fileno())
            require(S_ISREG(meta.st_mode) and meta.st_nlink == 1, 'not a private file')
            payload = stream.read()
    finally:
        os.close(fd)
    require(digest(payload) == expected, 'SHA256 '+relative)
    return payload


def axes(data):
    result = {}
    for key, name, labels in [('Y', 'years', Y), ('P', 'tickers', P)]:
        raw = data[name]
        require(type(raw) is dict and set(raw) == set(labels), 'axis '+name)
        require(all(type(v) in (float, int) and math.isfinite(v) for v in raw.values()), 'not finite')
        result[key] = [float(raw[label]) for label in labels]
    require(abs(math.fsum(result['Y'])-math.fsum(result['P'])) <= TOL, 'axis disagreement')
    return result


def inputs(root, state):
    state['stage'] = 'contract'
    verified(root, CARD, CARD_SHA)
    hashes = {INDEX: LOCK}
    index = json.loads(verified(root, INDEX, LOCK), object_pairs_hook=unique)['json']
    panels = {'A': {}, 'B': {}}

    def load(path):
        state['stage'] = path
        sha = hashes[path] = index[path][0]
        obj = json.loads(verified(root, path, sha), object_pairs_hook=unique)
        state['done'].append(path)
        return obj

    for side, records in panels.items():
        retro = load('state/retro_detail.json' if side == 'A' else 'state/retro_check_slices.json')
        for i in EARLY:
            for short in SIX:
                key = f'C{i}:'+short
                entry = retro[key]
                records[key] = axes(entry['slices'] if side == 'A' else entry)
        for i in LATE:
            suffix = 'author_01/analysis' if side == 'A' else ('check_02' if i == 124 else 'check')
            books = load(f'state/analiz{i}_{suffix}.json')['books']
            names = SIX if i != 128 else ['S5-1', 'S5-2', 'S6-1']
            for short in names+REF:
                key = f'C{i}:'+short
                records[key] = axes(books[short]['slices'])
    state['stage'] = 'input parity'
    for k, r in panels['A'].items():
        for axis in ('Y', 'P'):
            require(all(abs(a-b) <= TOL for a, b in zip(r[axis], panels['B'][k][axis])), k+' parity')
    return hashes, panels


def project(records):
    weighted = {k: {axis: [x/17 for x in values] for axis, values in axes.items()}
                for k, axes in records.items()}
    for key, row in weighted.items():
        rnd, short = key.split(':')
        if short in REF:
            continue
        yield key, row
        if int(rnd[1:]) in LATE:
            ref = 'REF118-'+short[:2]
            base = weighted[rnd+':'+ref]
            yield key+'~'+ref, {axis: [x-y for x, y in zip(v, base[axis])] for axis, v in row.items()}


def margin(v):
    total = math.fsum(v)
    mass = math.fsum(map(abs, v))
    drop = [math.fsum(v[:j]+v[j+1:]) for j in range(len(v))]
    return dict(values=v, total=total,
                neff=mass*mass/math.fsum(x*x for x in v) if mass else None,
                share=max(map(abs, v))/mass if mass else None,
                drop=drop, low=min(drop), high=max(drop),
                flip=[j for j, a in enumerate(drop) if total > 0 and a <= 0])


def quantize(value):
    return round(Fraction.from_float(value)*10**12)


def sign(x):
    return (x > 0)-(x < 0)


def scores(raw, q, b):
    if b == 4:
        raw = [math.fsum(raw[j:j+2]) for j in range(0, 7, 2)]
        q = [sum(q[j:j+2]) for j in range(0, 7, 2)]
    u = [sum(-v if mask >> j & 1 else v for j, v in enumerate(q)) for mask in range(1 << b)]
    return dict(raw=raw, x=q, zeros_raw=raw.count(0), zeros_grid=q.count(0),
                changed=[i for i in range(b) if sign(raw[i]) != sign(q[i])],
                U=u, D=sum(x*x for x in q))


def compare(a, i, b, j):
    u, v = a['U'][i], b['U'][j]
    s = sign(u) if a['D'] else 0
    t = sign(v) if b['D'] else 0
    if s != t or not s:
        return sign(s-t)
    return s*sign(u*u*b['D']-v*v*a['D'])


def grid(source, b, completed):
    rows = {}
    for k in sorted(source):
        rows[k] = scores(source[k]['Y']['values'], source[k]['q'], b)
        completed.append(k)
    winners = []
    L = 1 << b
    for i in range(L):
        best = next(iter(rows))
        for k, r in rows.items():
            if compare(r, i, rows[best], i) > 0:
                best = k
        winners.append(best)
    for r in rows.values():
        n = sum(compare(r, i, r, 0) >= 0 for i in range(L))
        nmax = sum(compare(rows[w], i, r, 0) >= 0 for i, w in enumerate(winners))
        r.update(n=n, nmax=nmax, bonf_N=min(L, N*n), floor_active=min(L, N << r['zeros_grid']))
    holm = 0
    for rank, k in enumerate(sorted(rows, key=lambda x: (rows[x]['n'], x)), 1):
        holm = min(L, max(holm, (len(rows)-rank+1)*rows[k]['n']))
        rows[k].update(rank=rank, holm=holm)
    return dict(rows=rows, L=L, floor_N=min(L, N), winners=winners)


def branch(side, records, state):
    result = dict(rows={}, grids={})
    state['stage'] = side+'/axes'
    for k, v in project(records):
        y = v['Y']
        result['rows'][k] = dict(Y=margin(y), P=margin(v['P']), q=list(map(quantize, y)),
                                 halves=[math.fsum(y[:4]), math.fsum(y[4:])])
        state['done'].append(side+'/axes/'+k)
    require(len(result['rows']) == M, 'family')
    for b in (7, 4):
        label = 'B'+str(b)
        state['stage'] = side+'/'+label
        completed = state.setdefault('masks', {})[side+'/'+label] = []
        result['grids'][label] = grid(result['rows'], b, completed)
    return result


def signs(data, k):
    row = data['rows'][k]
    values = row['halves'][:]
    for axis in ('Y', 'P'):
        r = row[axis]
        values.extend(r['values']+[r['total']]+r['drop'])
    for g in ('B7', 'B4'):
        values.extend(data['grids'][g]['rows'][k]['raw'])
    return list(map(sign, values))


def changes(a, b):
    keys = sorted(a['rows'])
    q = [k for k in keys if a['rows'][k]['q'] != b['rows'][k]['q']]
    changed = [k for k in keys if signs(a, k) != signs(b, k)]
    grids = {}
    for label in ('B7', 'B4'):
        l, r = a['grids'][label], b['grids'][label]
        rows = [k for k in keys if any(l['rows'][k][f] != r['rows'][k][f]
                for f in ('n', 'nmax', 'rank', 'holm', 'bonf_N', 'floor_active'))]
        winners = [i for i, (x, y) in enumerate(zip(l['winners'], r['winners']))
                   if x != y or compare(l['rows'][x], i, r['rows'][y], i)]
        grids[label] = dict(rows=rows, winners=winners)
    return dict(q=q, sign=changed, grids=grids)


def analyze(root, state):
    hashes, panels = inputs(root, state)
    a, b = [branch(k, panels[k], state) for k in 'AB']
    state['stage'] = 'differences'
    return dict(inputs=hashes, m=M, N=N, min_b_m=(20*M-1).bit_length(),
                min_b_N=(20*N-1).bit_length(), A=a, B=b, differences=changes(a, b))


def publish(stream, item):
    stream.write(json.dumps(item, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n')
    stream.flush()
    os.fsync(stream.fileno())


def run(root):
    folder = root/OUT
    require(not folder.parent.is_symlink(), 'output link')
    folder.mkdir(exist_ok=False)
    state = dict(done=[], stage='start')
    with (folder/'journal.jsonl').open('x') as stream:
        publish(stream, dict(status='START', code=digest(Path(__file__).read_bytes()), contract=CARD_SHA))
        try:
            result = analyze(root, state)
            state['stage'] = 'publication'
            path = folder/'result.json'
            with path.open('x') as target:
                publish(target, result)
            publish(stream, dict(status='SUCCESS', sha256=digest(path.read_bytes())))
        except BaseException as e:
            publish(stream, dict(status='ERROR', error=str(e), **state))
            raise


if __name__ == '__main__':
    run(ROOT)

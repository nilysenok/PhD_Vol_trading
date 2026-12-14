"""D-212. Exact signed squared T, rational rounding and complete enumeration."""
import hashlib
import json
import math
import os
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PAPERS = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
YEARS = list(map(str,range(2015,2022)))
N = 9459+11075
INDEX = 'state/revision_index_author_02/index.json'
LOCK = '72b5d8004e459c1d4070ae3f70cfb7eeafd3ef99618010ec68b6e792c40e8661'


def need(condition,reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def unique(items):
    result = dict(items)
    need(len(result)==len(items),'duplicate')
    return result


def read(path,expected):
    need(path.resolve()==path and path.is_file(),'unsafe path')
    b = path.read_bytes()
    need(sha(b)==expected,'file SHA')
    return json.loads(b,object_pairs_hook=unique)


def extract(s):
    out = []
    for field,cols in [('years',YEARS),('tickers',PAPERS)]:
        row = s[field]
        need(set(row)==set(cols),'axes')
        v = [row[k] for k in cols]
        need(all(type(x) in (float,int) and math.isfinite(x) for x in v),'numeric')
        out.extend(map(float,v))
    need(abs(math.fsum(out[:7])-math.fsum(out[7:]))<=2e-12,'annual tie')
    return out


def collect(log):
    ids = [f'S{fam}-{j}' for fam in (5,6) for j in (1,2,3)]
    inputs = {INDEX:LOCK}
    hashes = read(HERE/INDEX,LOCK)['json']
    def fetch(name):
        p = 'state/'+name+'.json'
        inputs[p] = hashes[p][0]
        return read(HERE/p,inputs[p])
    sets = []
    for side in ['A','B']:
        detail = fetch('retro_detail' if side=='A' else 'retro_check_slices')
        panel = {}
        for n in [*range(100,108),110,*range(112,122),124,125,126,128]:
            active = ids if n!=128 else [ids[i] for i in [0,1,3]]
            if n>121:
                name = f'analiz{n}_'+('author_01/analysis' if side=='A' else 'check_02' if n==124 else 'check')
                other = fetch(name)['books']
                active = active+['REF118-S5','REF118-S6']
            for row in active:
                key = f'C{n}:'+row
                rec = detail[key] if n<=121 else other[row]
                panel[key] = extract(rec if n<=121 and side=='B' else rec['slices'])
                log('KEY',side=side,key=key)
        sets.append(panel)
    a,b = sets
    need(len(a)==143 and a.keys()==b.keys(),'panel')
    for key in a:
        need(all(abs(x-y)<=2e-12 for x,y in zip(a[key],b[key])),'sides')
    return inputs,sets


def axis(v):
    total = math.fsum(v)
    norm = math.fsum(map(abs,v))
    squares = math.fsum(x*x for x in v)
    drop = [math.fsum(v[:i]+v[i+1:]) for i in range(len(v))]
    return dict(total=total,values=v,neff=norm**2/squares if norm else None,
                share=max(map(abs,v))/norm if norm else None,drop=drop,low=min(drop),
                high=max(drop),flip=[i for i,x in enumerate(drop) if x<=0<total])


def describe(v):
    y = v[:7]
    return dict(Y=axis(y),P=axis(v[7:]),halves=[math.fsum(y[:4]),math.fsum(y[4:])],
                q=[round(Fraction(x)*10**12) for x in y])


def sign(x):
    return (x>0)-(x<0)


def score(row,i):
    u = row['U'][i]
    return Fraction(u*abs(u),row['D'] or 1)


def grid(data,b):
    num = 1<<b
    rows = {}
    for key,row in sorted(data.items()):
        raw,x = row['Y']['values'],row['q']
        if b==4:
            raw = [math.fsum(raw[j:j+2]) for j in range(0,7,2)]
            x = [sum(x[j:j+2]) for j in range(0,7,2)]
        sums = [sum(x)]
        for term in x:
            sums += [u-2*term for u in sums]
        denom = sum(v*v for v in x)
        rows[key] = dict(raw=raw,x=x,zeros_raw=raw.count(0),zeros_grid=x.count(0),
                         changed=[j for j in range(b) if sign(x[j])!=sign(raw[j])],
                         U=sums,D=denom,n=sum(u>=sums[0] for u in sums),
                         floor_active=min(num,N*(1<<x.count(0))))
    winners = [max(rows,key=lambda key:score(rows[key],i)) for i in range(num)]
    maxima = [score(rows[key],i) for i,key in enumerate(winners)]
    holm = 0
    for j,key in enumerate(sorted(rows,key=lambda k:rows[k]['n'])):
        rec = rows[key]
        threshold = score(rec,0)
        holm = min(num,max(holm,(len(rows)-j)*rec['n']))
        rec.update(rank=j+1,holm=holm,nmax=sum(m>=threshold for m in maxima),
                   bonf_N=min(num,N*rec['n']))
    return dict(L=num,floor_N=min(num,N),winners=winners,rows=rows)


def evaluate(panel):
    weighted = {k:[v/17 for v in vs] for k,vs in panel.items()}
    rows = {}
    for key,v in weighted.items():
        name,k = key.split(':')
        if k.startswith('REF'):
            continue
        rows[key] = describe(v)
        if int(name[1:])>=124:
            ref = 'REF118-'+k[:2]
            rows[key+'~'+ref] = describe([a-b for a,b in zip(v,weighted[name+':'+ref])])
    need(len(rows)==156,'family')
    return dict(rows=rows,grids={f'B{b}':grid(rows,b) for b in (7,4)})


def signs(result,k):
    r = result['rows'][k]
    v = list(r['halves'])
    for j in ['Y','P']:
        v.extend(r[j]['values']+[r[j]['total']]+r[j]['drop'])
    for g in result['grids'].values():
        v.extend(g['rows'][k]['raw'])
    return list(map(sign,v))


def compare(a,b):
    ids = sorted(a['rows'])
    delta = dict(q=[k for k in ids if a['rows'][k]['q']!=b['rows'][k]['q']],
                 sign=[k for k in ids if signs(a,k)!=signs(b,k)],grids={})
    for label,left in a['grids'].items():
        right = b['grids'][label]
        changed = [k for k in ids if any(left['rows'][k][j]!=right['rows'][k][j]
            for j in ['n','nmax','rank','holm','bonf_N','floor_active'])]
        different = []
        for i,(l,r) in enumerate(zip(left['winners'],right['winners'])):
            if l!=r or score(left['rows'][l],i)!=score(right['rows'][r],i):
                different.append(i)
        delta['grids'][label] = dict(rows=changed,winners=different)
    return delta


def main():
    directory = HERE/'state/revision_stats_check_01'
    directory.mkdir(exist_ok=False)
    with (directory/'journal.jsonl').open('x') as stream:
        def log(status,**details):
            print(json.dumps(dict(status=status,**details)),file=stream,flush=True)
            os.fsync(stream.fileno())
        log('START',code=sha(Path(__file__).read_bytes()),plan=sha((HERE/'kartochki/REVISION_STATS.md').read_bytes()))
        stage = 'sources'
        try:
            inputs,panels = collect(log)
            result = dict(inputs=inputs,m=156,N=N,min_b_m=(20*156-1).bit_length(),
                          min_b_N=(20*N-1).bit_length())
            for stage,panel in zip(('A','B'),panels):
                result[stage] = evaluate(panel)
                log('EVALUATED',side=stage)
            stage = 'compare'
            result['differences'] = compare(result['A'],result['B'])
            p = directory/'result.json'
            with p.open('x') as f:
                json.dump(result,f,sort_keys=True,allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            log('SUCCESS',sha256=sha(p.read_bytes()))
        except BaseException as e:
            log('ERROR',stage=stage,kind=type(e).__name__,reason=str(e)[:90])
            raise


if __name__=='__main__':
    main()

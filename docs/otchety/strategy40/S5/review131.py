"""Reconcile published C131 R summaries only. No inputs, no paths to temporary outputs."""
import csv
from collections import Counter
from decimal import Decimal as D
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from review126128 import stats, dominates, COLUMNS, EPS

ROOT = Path(__file__).resolve().parents[1]/'S6'
PAIR = '4ff6c76f06f92a606b1a0e4824eb5b69b8d55071666a0412e5dd0e11859990a0'
SUMMARY = '4ff5b8b54d2ddf2619c2fa28828f702168d9550069a142f6c98ba19f0975d1c4'
F169 = '8af118b54d0fa22a3d48a6ae6a0e80c47b4a86be99d81bd2454e4e3eae504cfc'
NAMES = 'REF118 BASE LEFT RIGHT OLD DAY T'.split()
PP = D(100)/17
YEARS = tuple(map(str, range(2015,2022)))
SPLITS = dict(R=YEARS, R1=YEARS[:4], R2=YEARS[4:])


def require(ok, cause):
    if not ok:
        raise ValueError(cause)


def equal(x, y, tol=EPS):
    require(abs(D(x)-D(y))<=tol,(x,y))


def pin(name, key):
    raw = (ROOT/name).read_bytes()
    require(sha256(raw).hexdigest()==key,name)
    return raw.decode().splitlines()


def tables():
    p, q = map(json.loads,pin('market/pair01.jsonl',PAIR))
    a, b = map(json.loads,pin('market/summary01.jsonl',SUMMARY))
    require(a['pair']==PAIR and a['plan']==p['plan'],'binding')
    require([x['event'] for x in (p,q,a,b)]==['START','PASS','START','SUCCESS'],'events')
    require(all(x['calls']==0 for x in (p,q,a,b)),'calls')
    data = {}
    for key in 'scores amount C S V delta classes gate evening window loss execution'.split():
        spec = b['files'][key]
        lines = pin('market/tables/'+key+'.csv',spec['sha'])
        data[key] = list(csv.DictReader(lines))
        require(len(data[key])==spec['rows'],key)
    return data


def pick(rows,**filters):
    row, = [r for r in rows if all(r[k]==str(v) for k,v in filters.items())]
    return row


def cash(data):
    c,s = data['C'],data['S']
    vals = {(r['p'],r['r'],r['route']):{k:D(r[k]) for k in ('buys','net','fee','x','k')}
            for r in data['amount'] if r['state']=='ALL'}
    require(len(vals)==63,'amount')
    books, yearly = {},{}
    for i, p in enumerate(NAMES):
        total = vals[p,'R','ALL']
        sc = pick(data['scores'],p=p,view='primary')
        row = {k:D(sc[v]) for k,v in COLUMNS.items()}
        row.update(excess=total['x']*PP, k=total['k']*PP, fees=total['fee']*PP)
        books[p] = row
        equal(total['buys'],sc['vhodov'])
        yearly[p] = [D(pick(c,i=i,period=year)['net'])*PP for year in YEARS]
        for r,ys in SPLITS.items():
            a = vals[p,r,'ALL']
            for field in total:
                equal(a[field],vals[p,r,'NIGHT'][field]+vals[p,r,'DAY'][field])
                equal(total[field],vals[p,'R1','ALL'][field]+vals[p,'R2','ALL'][field])
            for field, column in [('x','xs'),('net','net')]:
                equal(a[field],sum(D(pick(c,i=i,period=y)[column]) for y in ys))
        for y in ('R',)+YEARS:
            line = pick(c,i=i,period=y)
            equal(line['fee'],D(line['u'])/2000)
            equal(line['net'],D(line['gross'])-D(line['fee']))
            equal(line['xs'],D(line['net'])-D(line['rf']))
        line = pick(c,i=i,period='R')
        for field in ('net','fee','u','gross','rf','xs'):
            equal(line[field],sum(D(pick(c,i=i,period=y)[field]) for y in YEARS))
        equal(line['fee'],total['fee'])
        equal(line['u'],2*total['buys'])
        for percent in (1,5,10):
            cut = pick(s,i=i,p=percent)
            equal(cut['n'],total['buys'])
            equal(cut['removed'],round(total['buys']*percent/100))
            equal(D(cut['top'])+D(cut['k']),total['net'])
            equal(cut['share'],D(cut['top'])/D(cut['positive']))
            if percent==5:
                equal(cut['k'],total['k'])
        print(p, 'X,K,DD,days,cost', *(f'{row[k]:.5f}' for k in ('excess','k','dd','days','fees')))
    return vals, books, yearly


def changes(data, vals):
    for p in NAMES[:-1]:
        subset = [r for r in data['classes'] if r['p']==p]
        for side,absent in [('T','P_ONLY'),(p,'T_ONLY')]:
            equal(vals[side,'R','ALL']['buys'],sum(int(r['n']) for r in subset if r['kind']!=absent))
        for r in SPLITS:
            delta = pick(data['delta'],p=p,r=r)
            a,b = vals['T',r,'ALL'], vals[p,r,'ALL']
            diff = {k:a[k]-b[k] for k in a}
            for k in ['x','k']:
                equal(delta['d'+k],diff[k])
            equal(diff['k'],D(delta['common'])+D(delta['other_t'])-D(delta['other_p']))
            if r=='R':
                for column,total in [('common','common'),('kt','other_t'),('kp','other_p')]:
                    equal(delta[total],sum(D(r[column]) for r in subset))
            def fmt(*terms):
                return ' '.join(f'{term*PP:+.5f}' for term in terms)
            print(p,r,'X K fee net gross rate',fmt(*(diff[k] for k in ('x','k','fee','net')),
                                                     diff['net']+diff['fee'],diff['net']-diff['x']))
            if p=='REF118':
                d = vals['T',r,'DAY']
                print('day X K net gross',fmt(d['x'],d['k'],d['net'],d['net']+d['fee']),
                      'common only_T -only_P',fmt(D(delta['common']),D(delta['other_t']),-D(delta['other_p'])))
        if p!='DAY':
            for side in ('T',p):
                if side=='REF118':
                    continue
                n = vals[side,'R','NIGHT']['buys']
                sig = [v for v in data['evening'] if v['p']==side and v['slice']=='SIGNAL']
                equal(pick(sig,result='BOTH')['n'],n)
                equal(pick(sig,result='REF_ONLY',cause='day_closed')['n'],vals['REF118','R','NIGHT']['buys']-n)


def scope(data, vals):
    for i, p in enumerate(NAMES[:-1]):
        for percent in (1,5,10):
            sub = [v for v in data['V'] if v['a']=='6' and v['b']==str(i) and v['p']==str(percent)]
            require(len(sub)==5,'V')
            for book, side, exclude in [('T','a','only_b'),(p,'b','only_a')]:
                line = pick(data['S'],i=NAMES.index(book),p=percent)
                equal(line['n'],sum(int(v['n']) for v in sub if v['kind']!=exclude))
                equal(line['removed'],sum(int(v['both'])+int(v['out_'+side]) for v in sub))
                equal(line['k'],sum(D(v['k_'+side]) for v in sub))
                equal(vals[book,'R','ALL']['net'],sum(D(v['net_'+side]) for v in sub))
            same = pick(sub,kind='same')
            equal(same['net_a'],same['net_b'])
    for r in ('R1','R2'):
        window = [v for v in data['window'] if v['r']==r]
        def total(k):
            return sum(int(v[k]) for v in window)
        def lost(reason):
            return int(pick(data['loss'],p='T',r=r,first=reason)['n'])
        equal(total('reached'),total('ready')+lost('not_ready'))
        equal(total('ready'),total('discount')+lost('no_discount'))
        equal(total('discount'),total('anchor')+lost('hole'))
        equal(total('anchor'),lost('filter')+lost('occupied_or_closed_day')+lost('filled'))
        equal(lost('filled'),vals['T',r,'DAY']['buys'])
    for route in ('DAY','NIGHT'):
        equal(pick(data['execution'],p='T',route=route,first='filled')['n'],vals['T','R',route]['buys'])


def gates(data):
    outcomes = Counter()
    seen = set()
    for r in data['gate']:
        key = (r['id'],r['test'])
        require(key not in seen,key)
        seen.add(key)
        diff = D(r['lhs'])-D(r['rhs'])
        equal(diff,r['diff'])
        op = r['op']
        orient = -diff if op=='LE' else diff
        equal(orient,r['oriented_diff'])
        bound = D(r['bound'])
        ok = {'GT':orient>bound,'GE':orient>=bound,'LE':orient>=bound}[op]
        require(r['status']==('PASS' if ok else 'FAIL'),key)
        outcomes[r['id'].split(':')[1],ok]+=1
    require(len(seen)==87,'gates')
    print(outcomes)


def frontier(books):
    for n in (126,128):
        prior = stats(n,'REF118-S6')
        for k,v in books['REF118'].items():
            equal(v,prior[k],D('.0005') if k in ('k','fees') else EPS)
    pool = {f'{n}-{i}':stats(n,f'S6-{i}') for n,i in ((126,1),(126,2),(126,3),(128,1))}
    pool.update({p:books[p] for p in ('T','REF118')})
    for axes in [('sh','year','dd','days'), ('excess','k','dd','days')]:
        print(axes,{p:[q for q,w in pool.items() if dominates(w,v,axes)] for p,v in pool.items()})


def signs(yearly):
    table = [s.strip('|').split('|') for s in pin('diagnostic/F169.md',F169) if s.startswith('| ')]
    def count(xs):
        return sum(sum(x*y for x,y in zip(xs,sign))>=sum(xs) for sign in product([-1,1],repeat=len(xs)))
    require(len(table)==14,'F169')
    for line in table[1:]:
        name,a,b,c,n,_,m = (v.strip().replace('−','-').replace(',','.') for v in line)
        if 'минус' in name:
            xs = [x-y for x,y in zip(yearly['T'],yearly[name.split()[-1]])]
        else:
            xs = yearly[name]
        for x,y in [(sum(xs[:4]),a),(sum(xs[4:]),b),(sum(xs),c)]:
            equal(x,y,D('.00005'))
        scaled = [round(v*10**10) for v in xs]
        equal(n,count(scaled))
        equal(m,count([sum(scaled[i:i+2]) for i in range(0,7,2)]))
        if name=='T минус REF118':
            print('by year',*(f'{x:+.5f}' for x in xs))
            print('omit',*(f'{sum(xs)-x:+.5f}' for x in xs))


if __name__=='__main__':
    data = tables()
    vals,books,yearly = cash(data)
    changes(data,vals)
    scope(data,vals)
    gates(data)
    frontier(books)
    signs(yearly)

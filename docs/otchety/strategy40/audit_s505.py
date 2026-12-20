"""Independently verify the three artificial S5-05 pairs and their support."""
import re
from collections import Counter
from fractions import Fraction as Q
from io import BytesIO

import pandas as pd
import pyarrow.parquet as pq

from audit_c131 import HERE, demand, lines, read
from audit_s504 import BASE, GIB, ROLES, digest

SOURCE = HERE/'S5/s505'
PINS = {
    'cash':'ae247ada450e8ba73e2d0e4f123cf7d9e6cb33c571a5a01b3bbe0b058f23140f',
    'positive':'1380b31277f663a6d841288fa38c5456947dd904b21f48b54a7f48d11ba99cbd',
    'matrix':'92e2bbc8946519aa2ab79e5f90070b840ae17fa256f4521dcf0d921f4cf8de8e',
}
ARMS = 'N M MA OA A MB OB B L CP CH C'.split()
BOOKS = ['REF118','E_REF',*ARMS,*['E_'+x for x in ARMS]]


def counts(mode):
    demand(mode in PINS,'unknown trial')
    # Seven years with 8 first purchases and 9 cancellations each.
    initial = (8,25,17,17,8,16,16,8,8,8,8,8)
    # 136 artificial dates, each with seven X and seven Y opportunities.
    added = (7,21,14,13,12,14,13,12,17,11,11,9)
    return {k:int(mode!='cash')*7*a+int(mode=='matrix')*136*b
            for k,a,b in zip(ARMS,initial,added)}


def support(c,mode):
    demand((c['primary'],c['extra'],c['count'])==(29,16,88),'coverage')
    if mode=='matrix':
        demand((c['supported'],c['core'],c['empty'])==(88,40,0),'matrix coverage')
        demand((c['minimum_dates'],c['minimum_papers'])==(68,17),'minimum')
        demand(c['activation']=={k:{'1':[25,32],'2':[22,32]} for k in ('day','E_')},'activation')
        demand(Counter(c['weights'])=={68:72,136:16},'weights')
    else:
        demand(c['supported']==c['core']==0 and c['empty']==88 and not c['weights']
               and not c['activation'] and c['minimum_dates'] is c['minimum_papers'] is None,'empty')


def role_files(folder,scope,rows,seen):
    demand(all(x['role']==folder.name for x in rows),'role')
    inv = rows[-1]['files']
    paths = list(folder.rglob('*'))
    demand(not any(x.is_symlink() for x in paths) and len(inv)==348
           and set(inv)=={x.relative_to(folder).as_posix() for x in paths if x.is_file()},'inventory')
    demand(sum(x.endswith('.parquet') for x in inv)==288,'Parquet count')
    for path,pin in inv.items():
        read(folder/path,pin)
    reg = read(folder/'attempts.csv',inv['attempts.csv']).splitlines(keepends=True)
    hist = lines(read(folder/'selected/lifecycle.jsonl',inv['selected/lifecycle.jsonl']))
    demand([x['status'] for x in hist]==['RUN_START']+['START','SUCCESS']*26+['RUN_SUCCESS'],'lifecycle')
    demand([x['name'] for x in hist[1:-1:2]]==['S5-05:'+x for x in BOOKS],'order')
    demand(len(reg)==27 and 0<rows[-1]['charged']<=scope['cap'],'CSV or budget')
    for i,rec in enumerate(rows[3:-1]):
        demand(rec['start']==hist[2*i+1] and digest(b''.join(reg[:i+2]))==rec['csv'],'registry')
        uid = rec['start']['attempt_id']
        demand(uid not in seen and re.fullmatch('[a-f0-9]{32}',uid) and hist[2*i+2]['attempt_id']==uid,'ID')
        seen.add(uid)
    return rows[-1]['charged']


def trials():
    seen = set()
    for mode,pin in PINS.items():
        folder = BASE/f'candidate505_{mode}_01'
        log = lines(read(folder/'wave.jsonl',pin))
        demand([r['status'] for r in log]==['START']+
               (['SETUP','OPEN','BOOT']+['CALL']*26+['PUBLISHED'])*2+['SUCCESS'],'state')
        s = log[0]
        demand(s['mode']==mode and s['name']==folder.name and s['calls_R']==0
               and s['cap']==2**28 and s['reserve']>=2*GIB+2**28,'scope')
        for file,pin in s['sources']['s505'].items():
            path=(SOURCE/file).resolve(strict=True)
            demand(HERE in path.parents,'pinned code')
            read(path,pin)
        sizes = [role_files(folder/role,s,log[1+30*j:31+30*j],seen) for j,role in enumerate(ROLES)]
        result = log[-1]['result']
        demand(result['maximum']==result['ref']['max_abs_table_delta']==0
               and all(len(result['roles'][r])==17 for r in ROLES),'comparison')
        books = result['books']
        demand(set(books)==set(BOOKS[1:]),'book names')
        nights = 0 if mode=='cash' else 119
        demand(books['E_REF']['trades']==result['execution']['buys']==nights,'evening')
        for k,count in counts(mode).items():
            demand(books[k]['trades']==count and books['E_'+k]['trades']==count+nights,k)
        support(result['coverage'],mode)
        print(mode,sizes,result['coverage']['supported'])
    demand(len(seen)==156,'calls')


def table(mode,role,book,kind):
    root=BASE/f'candidate505_{mode}_01'
    log=lines(read(root/'wave.jsonl',PINS[mode]))
    files=log[30*(1+ROLES.index(role))]['files']
    prefix='selected/id_'+('S5-05:'+book).encode().hex()+'_'
    matches=[p for p in files if p.startswith(prefix) and '/primary/' in p]
    file,=[f for f in matches if f.endswith('/primary/'+kind+'.parquet')]
    buf=read(root/role/file,files[file])
    return pq.ParquetFile(BytesIO(buf)).read(use_threads=False).to_pandas(use_threads=False)


def balances(requests,trades,shadow):
    # The two ledgers agree until the first underfunded order per name.
    def index(frame):
        by_key = {(r.ticker,r.vhod):r for r in frame.itertuples()}
        demand(len(by_key)==len(frame),'repeated purchase')
        return by_key
    settled = index(trades)
    limited = index(shadow)
    demand(settled.keys()==limited.keys(),'shadow keys')
    exact,free,last = {},{},{}
    totals = Counter()
    for r in requests.sort_values(['ticker','known']).itertuples():
        p = r.ticker
        if not r.accepted:
            demand(pd.isna(r.entry) and not r.full_short and r.full_need==0,'unaccepted')
            continue
        demand((p not in last or r.known>last[p]) and r.release>=r.known,'occupied')
        last[p] = r.release
        full,cash = exact.get(p,Q(1)),free.get(p,Q(1))
        demand((r.original_free,r.full_need,r.full_short)==
               (float(full),float(max(0,1-full)),full<1),'full cash')
        if pd.isna(r.entry):
            continue
        key = p,r.entry
        t = settled.pop(key)
        s = limited.pop(key)
        demand(t.vyhod==r.exit and r.release==r.entry and r.known<r.entry<t.vyhod,'execution')
        last[p] = t.vyhod
        # Count actual units after one fee on each side.
        units = Q(1)/(Q(str(t.cena_vhoda))*(1+Q(1,2000)))
        delta = units*Q(str(t.cena_vyhoda))*(1-Q(1,2000))-1
        exact[p] = full+delta
        free[p] = cash+delta if cash>=1 else cash
        demand((s.before,s.deficit,s.after,s.buy,s.short)==
               (float(cash),float(max(0,1-cash)),float(free[p]),cash>=1,cash<1),'shadow cash')
        totals[r.kind] += 1
        totals['bought'] += int(cash>=1)
        totals['short'] += int(full<1)
        totals['different'] += int(full!=cash)
    demand(not settled and not limited,'unclaimed')
    return totals


def cash_audit(mode):
    checks = {}
    for role in ROLES:
        for book in BOOKS[1:]:
            records = [table(mode,role,book,k) for k in ('requests','trades','cash')]
            summary = balances(*records)
            demand(checks.setdefault(book,summary)==summary,'cash parity')
    for k in ARMS:
        a,b = checks[k],checks['E_'+k]
        demand(a['NIGHT']==0 and b['NIGHT']==checks['E_REF']['NIGHT'],'night count')
        for side in ('FIRST','AGAIN'):
            demand(a[side]==b[side],'day count')
    return checks


if __name__=='__main__':
    trials()
    for mode in PINS:
        print(mode,dict(cash_audit(mode)['E_M']))

"""Verify artificial S5-03 trials and all six inventories. No market data or trading callbacks."""
from hashlib import sha256
from datetime import date,timedelta
import re

from audit_c131 import HERE, demand, lines, read

BASE = HERE.parents[2]/'data/run/strategy40/S5'
PINS = {
    'cash':'e6ab0e74aaa954af3762193c9d8fc21e6247aca07748e61a2662cba08ca7ba47',
    'positive':'0ee149e15ed4cf09aefed032244f782e4610bf62243df211c32dc7faa2387c28',
    'matrix':'986807066b7f5a338d33507c51a5943cfddb316a15cae1321d985849ca930202',
}
ROLES = ['author','independent']
ARMS = 'Q AP AR A BP BR B CQ CP CR C'.split()
BOOKS = ['REF118','E_REF',*ARMS,*['E_'+x for x in ARMS]]
GIB = 2**30
SOURCE = HERE/'S5/s503'
FORECAST = 'a6817e9e92f9bfa75621971e1b8c24016a47b8dc7c39c94d6652e9a648b52ddb'


def digest(raw):
    return sha256(raw).hexdigest()


def role_files(folder,scope,rows,seen):
    demand(all(x['role']==folder.name for x in rows),'role')
    inv = rows[-1]['files']
    paths = list(folder.rglob('*'))
    demand(not any(x.is_symlink() for x in paths) and len(inv)==323
           and set(inv)=={x.relative_to(folder).as_posix() for x in paths if x.is_file()},'inventory')
    demand(sum(x.endswith('.parquet') for x in inv)==267,'Parquet count')
    for path,pin in inv.items():
        read(folder/path,pin)
    reg = read(folder/'attempts.csv',inv['attempts.csv']).splitlines(keepends=True)
    hist = lines(read(folder/'selected/lifecycle.jsonl',inv['selected/lifecycle.jsonl']))
    demand([x['status'] for x in hist]==['RUN_START']+['START','SUCCESS']*24+['RUN_SUCCESS'],'lifecycle')
    demand([x['name'] for x in hist[1:-1:2]]==['S5-03:'+x for x in BOOKS],'order')
    demand(len(reg)==25 and 0<rows[-1]['charged']<=scope['cap'],'CSV or budget')
    for i,rec in enumerate(rows[3:-1]):
        demand(rec['start']==hist[2*i+1] and digest(b''.join(reg[:i+2]))==rec['csv'],'registry')
        uid = rec['start']['attempt_id']
        demand(uid not in seen and re.fullmatch('[a-f0-9]{32}',uid) and hist[2*i+2]['attempt_id']==uid,'ID')
        seen.add(uid)
    return rows[-1]['charged']


def trials():
    seen = set()
    for mode,pin in PINS.items():
        folder = BASE/f'candidate503_{mode}_01'
        log = lines(read(folder/'wave.jsonl',pin))
        demand([r['status'] for r in log]==['START']+
               (['SETUP','OPEN','BOOT']+['CALL']*24+['PUBLISHED'])*2+['SUCCESS'],'state')
        s = log[0]
        demand(s['mode']==mode and s['name']==folder.name and s['calls_R']==0
               and s['cap']==2**28 and s['reserve']>=2*GIB+2**28,'scope')
        sizes = [role_files(folder/role,s,log[1+28*j:29+28*j],seen) for j,role in enumerate(ROLES)]
        result = log[-1]['result']
        demand(result['maximum']==result['ref']['max_abs_table_delta']==0
               and all(len(result['roles'][r])==17 for r in ROLES),'comparison')
        books = result['books']
        demand(set(books)==set(BOOKS[1:]),'book names')
        if mode=='cash':
            demand(not any(b['trades'] for b in books.values()),'empty trial')
        if mode=='matrix':
            counts = dict(Q=2720,AP=2176,A=1088,AR=1088,BP=2176,B=1088,BR=1088,
                          CQ=2176,CP=1088,C=544,CR=544)
            demand(books['E_REF']['trades']==119 and all(books[c]['trades']==n and
                   books['E_'+c]['trades']==n+119 for c,n in counts.items()),'matrix')
        print(mode,sizes)
    demand(len(seen)==144,'calls')


def limits():
    day = date(2014,1,1)
    samples = []
    while day<=date(2021,12,30):
        samples.append(day)
        day += timedelta(days=1)
    year = len(samples)
    all_days = year*17
    weekday = sum(t.weekday()<5 for t in samples)*17
    traded = sum(t.weekday()<5 and t.year>=2015 for t in samples)*17
    result = {}
    for book in BOOKS:
        n = traded*(2 if book.startswith('E_') and book!='E_REF' else 1)
        limits = dict(best5_ranking=n,best5_selected=(n+19)//20,best5_reduced_days=all_days,
                      rate=year,dni=all_days,trades=n)
        if book in ('REF118','E_REF'):
            limits.update(decisions=weekday,events=weekday,orders=traded,ledger=2*n)
        if book=='REF118':
            limits.update(crossings=2*41*weekday,evening=weekday,source_calendar=year,
                          source_common=all_days,source_native=54*weekday,positions=all_days*144)
            for kind in ('base','adjusted'):
                for freq in ('calendar','nominal'):
                    limits[f'c105_rate_{kind}_{freq}']=year
        else:
            limits.update(cash=n,requests=n,transitions=2*n,vector=all_days*144)
            if book=='E_REF':
                limits.update(context=traded,units=17)
            if book in ARMS:
                limits.update(opportunity=traded)
        result.update({(book,k):size for k,size in limits.items()})
    return result


def estimate():
    log = lines(read(SOURCE/'estimate01.jsonl',FORECAST))
    demand([x['event'] for x in log]==['START','SCHEMA','MEASURED','SCHEMA','MEASURED','FITS']
           and all(x['calls']==0 for x in log) and log[0]['source']==PINS['matrix'],'estimate')
    for name,pin in log[0]['code'].items():
        read(HERE/'S5'/name,pin)
    for i,role in enumerate(ROLES):
        desc,m = log[1+2*i:3+2*i]
        demand(role==desc['role']==m['role'],'role')
        items = m['items']
        demand({(x['name'],x['kind']):x['rows'] for x in items}==limits(),'calendar bounds')
        demand([(a,b,n) for a,b,n,_ in desc['specs']]==[(x['name'],x['kind'],x['rows']) for x in items],
               'projection')
        demand(len(items)==len({(x['name'],x['kind']) for x in items})==267 and
               sum(x['rows'] for x in items)==desc['rows']==186142802,'size')
        demand(all(x['charge']>=x['size'] and x['charge']%desc['block']==0 and
                   re.fullmatch('[a-f0-9]{64}',x['sha']) for x in items),'charges')
        total = sum(x['charge'] for x in items)+log[0]['service']+log[0]['safety']
        demand(total==m['charge']==log[-1]['charges'][i]<=GIB,'limit')
        print(role,desc['rows'],len(items),total,GIB-total)
    return log


if __name__=='__main__':
    trials()
    estimate()

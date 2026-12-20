"""Verify three synthetic S6-03 pairs by SHA and check the coverage and timing oracles."""
import json
from hashlib import sha256
from math import log

import pyarrow.parquet as pq

from audit_c131 import HERE, BASE, demand, lines, read, unique

CASES = {
    'cash_02':'817f12bd5cf3da859bf52d22d9aa8676d747bd03cc5b470b491ffc43362426c3',
    'oracle_02':'353f1d63ea354cc159542ac2504a8f828cb69ee7be27af62fb8d238c7731729a',
    'matrix_02':'51942000fdd80ae71a4516e5f2496cc91bddfc571ba3cf04a28b48e65a1f2705',
}
KEYS='CTRL REF ALL IN BOUNCE EARLY A UPPER B BASE EQ C'.split()


def oracle(folder,start):
    name='id_'+start['name'].encode().hex()+'_'+start['attempt_id']
    trades=pq.read_table(folder/'selected'/name/'primary/trades.parquet').to_pylist()
    demand(len(trades)==int(start['name']!='S6-03:REF'),'oracle trade count')
    for row in trades:
        demand(row['ticker']=='AFLT' and row['cena_vhoda']==100 and row['cena_vyhoda']==102
               and str(row['vhod'])=='2018-02-16 18:20:00' and str(row['vyhod'])=='2018-02-19 10:10:00'
               and abs(row['rezultat']-log(1.02)+.001)<1e-14,'oracle price or time')


def coverage(rows):
    required=[r for r in rows if r['mandatory']]
    demand(len(required)==len({(r['center'],r['control'],r['group'],r['part']) for r in required})
           ==104,'group inventory')
    demand(all((r['status']=='PASS')==(r['dates']>=20 and r['tickers']>=5) for r in required),
           'support threshold')
    return (min(r['dates'] for r in required),min(r['tickers'] for r in required),
            sum(r['status']!='PASS' for r in required))


def matched(folder,case,result):
    family=json.loads(read(folder/'review/family.json'),object_pairs_hook=unique)
    variants=family['match']
    demand(set(variants)=={a+'_'+r for a in 'ABC' for r in ('R1','R2')},'matched pairs')
    dates,papers,bad=[],[],0
    for name,cells in variants.items():
        d=cells['all']
        for k in ('left','right'):
            side=d[k]
            dates.append(side['dates'])
            papers.append(side['papers'])
            enough=dates[-1]>=20 and papers[-1]>=5
            demand(side['enough']==enough,'matched support')
            bad+=int(not enough)
        if case=='matrix_02':
            demand(d['cells']==17 and d['weight']==(26 if name[0]=='C' else 24)
                   and abs(d['m1']-d['m2']-d['D'])<1e-12,'matched difference')
            if name[0]=='C':
                demand((d['left']['below'],d['left']['above'])==(2,24) and
                       (d['right']['below'],d['right']['above'])==(24,24),'edge cases')
        else:
            demand(d['D'] is None and not d['weight'],'empty effects')
    demand(sum(len(v)-1 for v in variants.values())==123,'omissions')
    expected=(24,17,0) if case=='matrix_02' else (0,0,12)
    demand((min(dates),min(papers),bad)==expected==
           (result['match_dates'],result['match_papers'],result['match_bad']),'matched totals')


def verify(case,seen):
    root=BASE/f'S603_{case}'
    entries=lines(read(root/'wave.jsonl',CASES[case]))
    result=entries[-1]['result']
    demand([r['event'] for r in entries]==['START']+(['CALL']*12+['PUBLISHED'])*2+['PASS']
           and entries[0]['history']==0 and entries[0]['kind']==case.split('_')[0],'synthetic')
    for name,pin in entries[0]['code'].items():
        path,=[home/name for home in (HERE,HERE/'S6',HERE/'S6/bounce') if (home/name).is_file()]
        read(path,pin)
    demand((result['views'],result['tables'],result['positions'])==(15,260,255)
           and 0<=result['max_abs']<2e-12,'comparison')
    for i,role in enumerate(['author','independent']):
        pub,folder=entries[13*(i+1)],root/role
        actual={str(f.relative_to(folder)):sha256(read(f)).hexdigest()
                for f in folder.rglob('*') if f.is_file()}
        demand(pub['role']==role and len(actual)==pub['entries']==305 and pub['charged']<256*2**20
               and actual==pub['inventory'] and sum(f.endswith('.parquet') for f in actual)==270,'tree')
        registry=read(folder/'attempts.csv').splitlines(keepends=True)
        demand(len(registry)==13,'registry')
        for j,key in enumerate(KEYS,1):
            entry=entries[13*i+j]
            start=entry['start']
            demand(start['name']=='S6-03:'+key and start['status']=='START' and
                   start['role']==entry['role']==role and start['inputs']==pub['bound'],'start')
            demand(start['attempt_id'] not in seen and start['attempt_id'].encode() in registry[j]
                   and sha256(b''.join(registry[:j+1])).hexdigest()==entry['registry'],'prefix')
            seen.add(start['attempt_id'])
            if case=='oracle_02' and key!='CTRL':
                oracle(folder,start)
        matched(folder,case,result)
        support=coverage(pq.read_table(folder/'review/support.parquet').to_pylist())
        expected=(24,17,0) if case=='matrix_02' else (0,0,104)
        demand(support==expected==(result['dates'],result['papers'],result['insufficient']),'coverage')
    return result['rows'],result['max_abs']


if __name__=='__main__':
    seen=set()
    for case in CASES:
        print(case,*verify(case,seen))
    demand(len(seen)==72,'attempts')

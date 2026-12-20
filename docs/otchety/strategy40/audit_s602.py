"""Verify three synthetic S6-02 pairs by SHA and check the coverage and timing oracles."""
from hashlib import sha256
from math import log

import pyarrow.parquet as pq

from audit_c131 import HERE, BASE, demand, lines, read

CASES = {
    'cash_05':'bc514518933ed9d73377609b38c7806e02c7e57d787b0d9bfcb96aae384ec9ab',
    'oracle_02':'2a0d2cfc62754f27a5b7c91f8fe6afea1ee6945ea48584ef0abc7cbc35ba87cd',
    'matrix_02':'a04b8f9914d3e9cb98859d694ccdcd1ae484edee209c51628b461ba5989d80c2',
}
KEYS='CTRL REF ALL N MA A TT BT TZ BZ RC C'.split()


def oracle(folder,start):
    name='id_'+start['name'].encode().hex()+'_'+start['attempt_id']
    trades=pq.read_table(folder/'selected'/name/'primary/trades.parquet').to_pylist()
    demand(len(trades)==int(start['name']!='S6-02:REF'),'oracle trade count')
    for row in trades:
        demand(row['ticker']=='AFLT' and row['cena_vhoda']==100 and row['cena_vyhoda']==102
               and str(row['vhod'])=='2018-02-16 18:20:00' and str(row['vyhod'])=='2018-02-19 10:10:00'
               and abs(row['rezultat']-log(1.02)+.001)<1e-14,'oracle price or time')


def coverage(rows):
    required=[r for r in rows if r['mandatory']]
    demand(len(required)==len({(r['center'],r['control'],r['group'],r['part']) for r in required})
           ==128,'group inventory')
    demand(all((r['status']=='PASS')==(r['dates']>=20 and r['tickers']>=5) for r in required),
           'support threshold')
    return (min(r['dates'] for r in required),min(r['tickers'] for r in required),
            sum(r['status']!='PASS' for r in required))


def verify(case,seen):
    root=BASE/f'S602_{case}'
    entries=lines(read(root/'wave.jsonl',CASES[case]))
    result=entries[-1]['result']
    demand([r['event'] for r in entries]==['START']+(['CALL']*12+['PUBLISHED'])*2+['PASS']
           and entries[0]['history']==0 and entries[0]['kind']==case.split('_')[0],'synthetic')
    for name,pin in entries[0]['code'].items():
        path,=[home/name for home in (HERE,HERE/'S6',HERE/'S6/balance') if (home/name).is_file()]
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
            demand(start['name']=='S6-02:'+key and start['status']=='START' and
                   start['role']==entry['role']==role and start['inputs']==pub['bound'],'start')
            demand(start['attempt_id'] not in seen and start['attempt_id'].encode() in registry[j]
                   and sha256(b''.join(registry[:j+1])).hexdigest()==entry['registry'],'prefix')
            seen.add(start['attempt_id'])
            if case=='oracle_02' and key!='CTRL':
                oracle(folder,start)
        support=coverage(pq.read_table(folder/'review/support.parquet').to_pylist())
        expected=(23,17,0) if case=='matrix_02' else (0,0,128)
        demand(support==expected==(result['dates'],result['papers'],result['insufficient']),'coverage')
    return result['rows'],result['max_abs']


if __name__=='__main__':
    seen=set()
    for case in CASES:
        print(case,*verify(case,seen))
    demand(len(seen)==72,'attempts')

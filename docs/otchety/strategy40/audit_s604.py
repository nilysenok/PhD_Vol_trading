"""S6-04, coordinator audit of three artificial inputs only. No strategy calculations."""
from bisect import bisect_left
from collections import Counter
from datetime import datetime, timedelta
from hashlib import sha256
from io import BytesIO
from math import log

import pyarrow.parquet as pq

from audit_c131 import HERE, BASE, demand, lines, read

CASES = {
    'cash':'ff1402ef11048d3f699dd38ad2f75532a27a5fb12fed47837b1ca8b9f7df0825',
    'oracle':'d17b86aabf2e912f457f48f67d5667497faffd4dc11fbf7e6fb7f8a761f93f9a',
    'matrix':'a99c0c7fe51e45e51403d62df373a0b4b5bac9cdb1715b23af300d5f470b16f4',
}
KEYS='CTRL REF Q LO HA HI ZB HB BOX HC A B C E_Q E_HA E_HB E_HC E_A E_B E_C'.split()
SAMPLE=datetime(2018,2,16,14,10)


def coverage(data):
    ids={(r['center'],r['control'],r['group'],r['part']) for r in data}
    demand(len(ids)==len(data)==192 and all(r['part'] in ('R1','R2') for r in data),'coverage')
    demand(all((r['status']=='PASS')==(r['dates']>=20 and r['tickers']>=5) for r in data),'threshold')
    return min(r['dates'] for r in data),min(r['tickers'] for r in data),sum(r['status']!='PASS' for r in data)


def oracle(k,trades):
    demand(len(trades)==int(k not in ('REF','ZB')),'oracle trades')
    for t in trades:
        minutes,price={'A':(30,102),'B':(30,102),'C':(40,97)}.get(k.removeprefix('E_'),(200,101))
        demand(t['ticker']=='AFLT' and t['vhod']==SAMPLE and t['cena_vhoda']==99.25 and
               t['vyhod']==SAMPLE+timedelta(minutes=minutes) and t['cena_vyhoda']==price and
               abs(t['rezultat']-log(price/99.25)+.001)<1e-14,'oracle dates or money')


def first_openings(rows, key, read_book):
    times=read_book('positions',['ticker','vremya','open']).to_pydict()
    market={}
    for stock,t,price in zip(times['ticker'],times['vremya'],times['open']):
        market.setdefault(stock,[]).append((t,price))
    demand(len(market)==17 and all(all(x[0]<y[0] for x,y in zip(g,g[1:]))
                                 for g in market.values()),'opening dates')
    sales=read_book('campaigns').to_pylist()
    trades={(t['ticker'],t['vhod']):t for t in rows}
    demand(len(trades)==len(rows)==len(sales),'campaigns')
    late,missing=[],0
    for s in sales:
        ticker,entry=s['ticker'],s['entered']
        t=trades.pop((ticker,entry))
        b=market[ticker]
        demand(b[s['entry_bar']]==(entry,t['cena_vhoda']),'entry')
        sixth=entry.replace(hour=10,minute=0)
        weekdays=0
        while weekdays<6:
            sixth+=timedelta(days=1)
            weekdays+=int(sixth.weekday()<5)
        demand(s['sixth']==sixth and entry<s['due']<=s['cap']<=sixth,'deadline')
        first=bisect_left(b,(s['due'],))
        if first<len(b):
            sold,price=b[first]
            demand(s['sold_at']==sold==t['vyhod'] and s['exit_bar']==first and
                   price==t['cena_vyhoda'],'first available opening')
            end=sold
        else:
            # The last observed M10 ends ten minutes after its opening timestamp.
            demand(t['vyhod'] is t['cena_vyhoda'] is s['sold_at'] is None and
                   s['exit_bar']==-1 and s['own']==b[-1][0]+timedelta(minutes=10),'censored')
            missing+=1
            end=s['own']
        days=sum((entry+timedelta(days=d)).weekday()<5
                 for d in range(1,(end.date()-entry.date()).days+1))
        demand(s['weekdays']==days and s['over6']==(days>6) and
               s['beyond_time']==(end>sixth),'late count')
        if days>6:
            late.append((ticker,entry,s['due'],end,days))
        if key in ('C','E_C','HC','E_HC') and entry==SAMPLE and ticker in ('AFLT','ALRS'):
            demand(s['due']==entry+timedelta(minutes=190 if key in ('C','E_C') else 200) and
                   end==entry+timedelta(minutes=210 if ticker=='AFLT' else 220),'shared liquidation')
    return late,missing


def verify(case,seen):
    root=BASE/f'S604_{case}_01'
    entries=lines(read(root/'wave.jsonl',CASES[case]))
    result=entries[-1]['result']
    demand([r['event'] for r in entries]==['START']+(['CALL']*20+['PUBLISHED'])*2+['PASS']
           and entries[0]['history']==0 and entries[0]['kind']==case,'synthetic')
    for name,pin in entries[0]['code'].items():
        paths=[home/name for home in (HERE,HERE/'S6',HERE/'S6/rotation',HERE/'S6/bounce',
                                      HERE/'S5/peer04') if (home/name).is_file()]
        demand(len([p for p in paths if sha256(read(p)).hexdigest()==pin])==1,'code '+name)
    demand((result['views'],result['tables'],result['positions'])==(23,423,391)
           and 0<=result['max_abs']<2e-12,'comparison')
    for i,role in enumerate(['author','independent']):
        pub,folder=entries[21*(i+1)],root/role
        actual={str(f.relative_to(folder)):sha256(read(f)).hexdigest()
                for f in folder.rglob('*') if f.is_file()}
        demand(pub['role']==role and len(actual)==pub['entries']==484 and pub['charged']<256*2**20
               and actual==pub['inventory'] and sum(f.endswith('.parquet') for f in actual)==433,'tree')
        def table(f,columns=None):
            data=read(folder/f,actual[f])
            return pq.ParquetFile(BytesIO(data)).read(columns=columns,use_threads=False)
        registry=read(folder/'attempts.csv').splitlines(keepends=True)
        demand(len(registry)==21,'registry')
        late=[]
        censored=0
        for j,key in enumerate(KEYS,1):
            entry=entries[21*i+j]
            start=entry['start']
            demand(start['name']=='S6-04:'+key and start['status']=='START' and
                   start['role']==entry['role']==role and start['inputs']==pub['bound'],'start')
            uid=start['attempt_id']
            demand(uid not in seen and uid.encode() in registry[j]
                   and sha256(b''.join(registry[:j+1])).hexdigest()==entry['registry'],'prefix')
            seen.add(uid)
            if key=='CTRL':
                continue
            def load(kind,columns=None):
                path='selected/id_'+start['name'].encode().hex()+'_'+uid+'/primary/'
                return table(path+kind+'.parquet',columns)
            trades=load('trades').to_pylist()
            demand(len(trades)==result['trades'][key],'trade count')
            if case=='cash':
                demand(not trades,'cash')
            elif case=='oracle':
                oracle(key,trades)
            elif key=='REF':
                ref,=trades
                demand(ref['ticker']=='AFLT' and ref['vhod']==SAMPLE.replace(hour=18,minute=20)
                       and ref['vyhod']==datetime(2018,2,19,10,10),'evening reference')
            else:
                if key in ('C','HC','E_C','E_HC'):
                    sample=[(t['ticker'],t['vhod']) for t in trades if t['vhod'].date()==SAMPLE.date()]
                    demand(sorted(sample)==[('AFLT',SAMPLE),('ALRS',SAMPLE)],'evening effect')
                over,missing=first_openings(trades,key,load)
                late.extend(over)
                censored+=missing
        support=coverage(table('review/support.parquet').to_pylist())
        expected=(40,17,0) if case=='matrix' else (0,0,192)
        demand(support==expected==(result['dates'],result['papers'],result['insufficient']),'coverage')
        demand(len(late)==result['over6']==(22 if case=='matrix' else 0),'late inventory')
        if i:
            demand(previous==(Counter(late),censored),'calendar agreement')
        previous=(Counter(late),censored)
    return result['rows'],result['max_abs'],len(late),len(set(late)),censored


if __name__=='__main__':
    seen=set()
    for case in CASES:
        print(case,*verify(case,seen))
    demand(len(seen)==120,'attempts')

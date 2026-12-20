"""Audit only pinned artificial S6-05 publications. No orders or market data."""
from collections import Counter
from datetime import datetime, timedelta
from hashlib import sha256
from io import BytesIO
from math import log

import pyarrow.parquet as pq

from audit_c131 import HERE, BASE, demand, lines, read
from audit_s605_weights import check_matches


CASES = {
    'cash':'519dc65dcb59224ff388dba68aca42c7897d99f0c46793c4f4a17fe3ce8df77f',
    'oracle':'9ce1b01b52849c13c593a043ac6b94a045a9354687f0eb36e72d799a4d51673c',
    'matrix':'a51c8b733ed47f08e7f078096f67d55bca621d57a41b5280da1d6de0904007f4',
}
KEYS = 'CTRL REF ALL AU AD AJ AF A BU BJ BF B CM CX CY CF CG CS C'.split()
PARTS = {'R1','R2'}


def coverage(data,result):
    ids={(r['center'],r['control'],r['group'],r['part']) for r in data}
    demand(len(ids)==len(data)==28*16*2+24+28 and all(r['part'] in PARTS for r in data),'coverage')
    for r in data:
        d,s=r['dates'],r['tickers']
        demand(max(d,s)<=r['keys']<=d*s and s<=17,'counts')
        demand(r['status']==('PASS' if d>=20 and s>=5 else 'INSUFFICIENT'),'threshold')
    required=[r for r in data if r['mandatory']]
    demand(Counter((r['center'],r['part']) for r in required)==
           {(c,p):n for c,n in zip('ABC',(32,26,42)) for p in PARTS},'support by center')
    demand((min(r['dates'] for r in required),min(r['tickers'] for r in required),
            sum(r['status']!='PASS' for r in required))==
           (result['dates'],result['papers'],result['insufficient']),'support headline')


def durations(records,trades,result):
    seen=set()
    totals=Counter()
    for r in records:
        a,b=r['entry'],r['stop']
        idx=(r['path'],r['ticker'],a)
        demand(idx in trades and idx not in seen and a<b,'trade')
        seen.add(idx)
        sale=trades[idx]
        demand((r['marked'] and sale is None) or (not r['marked'] and sale==b),'exit')
        d=a.date()
        days=[]
        while len(days)<6 or d<b.date():
            d+=timedelta(days=1)
            if d.weekday()<5:
                days.append(d)
        sixth=datetime.combine(days[5],datetime.min.time()).replace(hour=10)
        num=sum(x<=b.date() for x in days)
        demand((r['sixth'],r['days'],r['over6'],r['delayed'])==
               (sixth,num,num>6,b>sixth),'weekday limit')
        totals[r['path']]+=int(num>6)
    demand(seen==set(trades) and {k:totals[k] for k in KEYS[1:]}==result['long'],'holding count')


def oracle(t):
    demand(t['ticker']=='AFLT' and t['vhod']==datetime(2018,2,16,18,20)
           and t['vyhod']==datetime(2018,2,19,10,10) and t['cena_vhoda']==100
           and t['cena_vyhoda']==102 and abs(t['rezultat']-(log(1.02)-.001))<2e-12,'oracle')


def verify(case,seen):
    root=BASE/f'S605_{case}_01'
    entries=lines(read(root/'wave.jsonl',CASES[case]))
    demand([r['event'] for r in entries]==['START']+(['CALL']*19+['PUBLISHED'])*2+['PASS']
           and entries[0]['history']==0 and entries[0]['kind']==case,'synthetic')
    demand(len(entries[0]['code'])==27,'bindings')
    for name,pin in entries[0]['code'].items():
        paths=[home/name for home in (HERE,HERE/'S6',HERE/'S6/conflict',HERE/'S5/peer605')
               if (home/name).is_file()]
        demand(len([p for p in paths if sha256(read(p)).hexdigest()==pin])==1,'code '+name)
    result=entries[-1]['result']
    demand((result['views'],result['tables'],result['positions'])==(22,387,374)
           and 0<=result['max_abs']<2e-12,'comparison')
    for i,role in enumerate(['author','independent']):
        pub,folder=entries[20*(i+1)],root/role
        actual={str(f.relative_to(folder)):sha256(read(f)).hexdigest()
                for f in folder.rglob('*') if f.is_file()}
        demand(pub['role']==role and len(actual)==pub['entries']==446 and pub['charged']<256*2**20
               and actual==pub['inventory'] and sum(f.endswith('.parquet') for f in actual)==397,'tree')
        def table(f,columns=None):
            data=read(folder/f,actual[f])
            return pq.ParquetFile(BytesIO(data)).read(columns=columns,use_threads=False).to_pylist()
        registry=read(folder/'attempts.csv').splitlines(keepends=True)
        demand(len(registry)==20,'registry')
        fills={}
        for j,key in enumerate(KEYS,1):
            entry=entries[20*i+j]
            start=entry['start']
            demand(start['name']=='S6-05:'+key and start['status']=='START' and
                   start['role']==entry['role']==role and start['inputs']==pub['bound'],'start')
            uid=start['attempt_id']
            demand(uid not in seen and uid.encode() in registry[j]
                   and sha256(b''.join(registry[:j+1])).hexdigest()==entry['registry'],'prefix')
            seen.add(uid)
            if key=='CTRL':
                continue
            path='selected/id_'+start['name'].encode().hex()+'_'+uid+'/primary/'
            trades=table(path+'trades.parquet')
            demand(len(trades)==result['trades'][key],'trade count')
            if case=='cash' or (case=='oracle' and key=='REF'):
                demand(not trades,'cash')
            elif case=='oracle':
                t,=trades
                oracle(t)
            for t in trades:
                idx=(key,t['ticker'],t['vhod'])
                demand(idx not in fills,'repeated trade')
                fills[idx]=t['vyhod']
        def review(k,cols=None):
            return table('review/'+k+'.parquet',cols)
        durations(review('holds'),fills,result)
        coverage(review('support'),result)
        cols=['den','ticker','A','B','C','CG']+[k+p for k in ('h_','band_') for p in 'ABC']
        cols+=['fill_'+v for v in ('AJ','AF','BF','CF','CG','CS')]
        ranked=review('ranks',['path','ticker','vhod','part','value'])
        demand(len(ranked)==2*len(fills),'two rankings per entry')
        for r in ranked:
            p='R1' if r['vhod'].year<2019 else 'R2'
            demand(r['part'] in ('R',p),'ranking boundary')
        ranks=[r for r in ranked if r['part']!='R']
        for group in (ranks,[r for r in ranked if r['part']=='R']):
            demand({(r['path'],r['ticker'],r['vhod']) for r in group}==set(fills),'rank keys')
        rights=review('rights',cols)
        demand(len(rights)==result['opportunities'] and len(fills)==len(ranks),'inventory')
        stats,=lines(read(folder/'review/family.json',actual['review/family.json']))
        counts=check_matches(rights,ranks,stats['match'])
        legs=[pair['all'][side] for pair in stats['match'].values() for side in ('left','right')]
        demand((min(r['dates'] for r in legs),min(r['papers'] for r in legs),
                sum(not r['enough'] for r in legs))==
               (result['match_dates'],result['match_papers'],result['match_bad']),'D support')
        if case=='matrix':
            demand(result['trades']['REF']==121 and not any(result['long'].values())
                   and result['dates']==52 and result['papers']==17,'matrix')
            demand(counts['absent']==counts['zero']==0,'matrix contrasts')
        else:
            demand(counts['absent']==301 and counts['zero']==0,'empty controls')
        expected=(0,0,0) if case=='matrix' else (200,28,14)
        demand((result['insufficient'],result['match_bad'],result['absent'])==expected,'group power')
        if i:
            demand(prior==counts,'roles')
        prior=counts
    return result['rows'],result['max_abs'],counts


if __name__=='__main__':
    seen=set()
    for case in CASES:
        print(case,*verify(case,seen))
    demand(len(seen)==114,'attempts')

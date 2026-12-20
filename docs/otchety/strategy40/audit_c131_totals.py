"""Reconcile two published summaries for C131. Only signed aggregates, no new market reads."""
from collections import Counter
import csv
from io import StringIO
import json
from math import fsum
import os
import re
import sys
from datetime import datetime, timezone

from audit_c131 import HERE, demand, lines, read, sha256

MARKET = HERE/'S6/market'
PATHS = 'REF118 BASE LEFT RIGHT OLD DAY T'.split()
PARTS = ('R','R1','R2')
F169 = 'fbe3e6f781b4414d1f74ff0c87ea2e897810886ed0487b56f69ac8a178f0b169'
MARKET_PIN = '4ff5b8b54d2ddf2619c2fa28828f702168d9550069a142f6c98ba19f0975d1c4'


def check(emit):
    start, end = lines(read(MARKET/'summary01.jsonl',MARKET_PIN))
    pair, done = lines(read(MARKET/'pair01.jsonl',start['pair']))
    demand(start['event']==pair['event']=='START' and done['event']=='PASS' and
           pair['plan']==start['plan'] and end['event']=='SUCCESS' and
           all(e['calls']==0 for e in (start,end,pair,done)),'market receipt')
    f = lines(read(HERE/'S6/diagnostic/result01.jsonl',F169))[-1]
    demand(f['event']=='PASS' and f['calls']==0,'F169')
    data = {}
    for p in (MARKET/'tables').glob('*.csv'):
        ref = end['files'][p.stem]
        rows = list(csv.DictReader(StringIO(read(p,ref['sha']).decode())))
        demand(len(rows)==ref['rows'],p.stem)
        data[p.stem] = rows
    demand(len(data)==16 and len(data['gate'])==87,'publication count')
    errors = []

    def agree(a,b,why):
        diff = abs(float(a)-float(b))
        demand(diff<=2e-12,why)
        errors.append(diff)

    def one(name,**keys):
        row, = [r for r in data[name] if all(r[k]==str(v) for k,v in keys.items())]
        return row

    def money(policy,period='R',route='ALL'):
        r = one('amount',p=policy,r=period,route=route,state='ALL')
        return {k:float(r[k]) for k in ('buys','net','fee','x','k')}

    for i,name in enumerate(PATHS):
        years = [one('C',i=i,period=y) for y in range(2015,2022)]
        total = one('C',i=i,period='R')
        for k in ('net','gross','rf','u','fee','xs'):
            agree(total[k],fsum(float(y[k]) for y in years),(name,k))
        for row in [*years,total]:
            agree(float(row['gross'])-float(row['fee']),row['net'],'net')
            agree(float(row['net'])-float(row['rf']),row['xs'],'excess')
            agree(float(row['u'])*.0005,row['fee'],'fee')
        a = money(name)
        for k,z in [('x','xs'),('net','net'),('fee','fee')]:
            agree(a[k],total[z],(name,k))
        agree(a['buys'],one('scores',p=name,view='primary')['vhodov'],'purchases')
        for cut in (1,5,10):
            row = one('S',i=i,p=cut)
            agree(a['net'],float(row['k'])+float(row['top']),'campaign split')
            if cut==5:
                agree(a['k'],row['k'],'K')
        for r in PARTS:
            all_, day, night = [money(name,r,k) for k in ('ALL','DAY','NIGHT')]
            for k in all_:
                agree(all_[k],day[k]+night[k],(name,r,k))
        for branch in f['summary'].values():
            stats = branch['C131:'+name+'-S6']
            for observed,group in zip([stats['total'],*stats['parts']],[years,years[:4],years[4:]]):
                agree(observed,fsum(float(y['net']) for y in group)/17,'F169')
            if name!='T':
                diff = branch['C131:T-S6~'+name+'-S6']
                agree(diff['total'],(money('T')['net']-a['net'])/17,'difference')
        if name!='T':
            for r in PARTS:
                row = one('delta',p=name,r=r)
                for k in ('x','k'):
                    agree(row['d'+k],money('T',r)[k]-money(name,r)[k],(name,r,k))
        emit('POLICY',name=name,checked=len(errors))
    parts = {}
    for route in ['DAY','NIGHT','ALL']:
        a,b = [money(p,route=route) for p in ('T','REF118')]
        change = {k:(a[k]-b[k])*100/17 for k in ('net','fee','k','x')}
        parts[route] = dict(change, gross=change['net']+change['fee'],buys=int(a['buys']-b['buys']))
    emit('PASS',compared=len(errors),worst=max(errors),difference_pp=parts,
         gates=Counter(r['status'] for r in data['gate']))


if __name__=='__main__':
    filename, = sys.argv[1:]
    demand(re.fullmatch('C131_totals_[0-9]{2}.jsonl',filename),'new log needed')
    with (HERE/filename).open('x') as out:
        def log(event,**items):
            print(json.dumps(dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),
                                  **items),sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',code=sha256(read(HERE/'audit_c131_totals.py')).hexdigest(),market=MARKET_PIN,f169=F169)
        try:
            check(log)
        except BaseException as exc:
            log('ERROR',reason=str(exc)[:240])
            raise

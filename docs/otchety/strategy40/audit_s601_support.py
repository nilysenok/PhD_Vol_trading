"""Reconcile the decision with published aggregates only. No engine, orders or price data."""
from collections import defaultdict
import csv
from io import StringIO
import json
from math import fsum

from audit_c131 import HERE, demand, lines, read
from audit_pair01 import ARMS, digest, s6

FOLDER = HERE/'S6/study'
TRIAL = 'a58331b57fbddf287ab5d86483a70f78237309674c1d047001ca4f9e0f727f9e'
PLAN = '467dbebad86bba1fd4b9809a97b812749abbeed2b07b4bfde8af80478e024069'
PAIR = '163630d00954256f148bfbb9d34688db1fdadd0db5ff6c683c366e0b554471dd'
SUMMARY = '1ad0796daa5de7d5a08c948b952ab30efd95b20624a37a14fbd937d22ed09000'
PERIODS = ['R1','R2']
PAIRINGS = [(a,b) for a,c in zip('ABC',('RA','UB','HC')) for b in (c,'N','REF')]
GROUPS = {'left','right','both','filled_both','filled_changed','filled_left','filled_right',
          'bought_left','bought_right'}


def published():
    p,q = lines(read(FOLDER/'pair01.jsonl',PAIR))
    a,b = lines(read(FOLDER/'summary01.jsonl',SUMMARY))
    demand(p['plan']==a['plan']==PLAN and a['pair']==PAIR and a['event']==p['event']=='START'
           and q['event']=='PASS' and b['event']=='SUCCESS' and
           all(r['calls']==0 for r in (p,q,a,b)),'summary receipts')
    demand(len(q['details'])==12 and max(v['max_abs'] for v in q['details'].values())<=2e-12,
           'reconciliation')
    demand(len(b['files'])==20,'published summaries')
    for path,info in b['files'].items():
        demand(path.isidentifier(),'aggregate name')
        raw = read(FOLDER/'tables'/(path+'.csv'),info['sha'])
        rows = list(csv.DictReader(StringIO(raw.decode())))
        demand(info['rows']==len(rows),'aggregate row count')
        yield path,rows


def verify_support(data,match):
    executed = defaultdict(int)
    active = defaultdict(int)
    opportunities = defaultdict(int)
    for r in data['execution']:
        p,part = r['path'],r['part']
        n,a,f = (int(r[k]) for k in ('n','allowed','filled'))
        demand(p in ARMS[1:] and part in PERIODS and 0<=f<=a<=n,'execution')
        opportunities[p] += n
        executed[p] += f
        if r['state']!='OUTSIDE_ANCHOR':
            active[p,part] += f
    demand(executed==match['report']['trades'] and
           set(opportunities.values())=={match['report']['opportunities']},'opportunities')
    groups = {}
    failures = {k:set() for k in 'ABC'}
    for r in data['support']:
        a,b,part,g = (r[k] for k in ('center','control','part','group'))
        n,d,t = (int(r[k]) for k in ('keys','dates','tickers'))
        demand(0<=d<=n and 0<=t<=min(17,n) and n<=d*t,'group size')
        required = {'REF':{'filled_both','filled_changed'},
                    'UB':{'left','right','bought_left','bought_right'}}.get(b,{'both','right'})
        valid = d>=20 and t>=5
        demand(r['status']==('PASS' if valid else 'INSUFFICIENT')
               and r['mandatory']==str(g in required),'support')
        if g in required and not valid:
            failures[a].add('/'.join((b,part,g)))
        groups[a,b,part,g] = n
    keys = {(a,b,s,g) for a,b in PAIRINGS for s in PERIODS for g in GROUPS}
    demand(len(data['support'])==len(keys) and set(groups)==keys,'groups')
    for a,b in PAIRINGS:
        for s in PERIODS:
            both = groups[a,b,s,'filled_both']
            left = groups[a,b,s,'filled_left']
            right = groups[a,b,s,'filled_right']
            demand(both+left==active[a,s] and both+right==active[b,s]
                   and left+right==groups[a,b,s,'filled_changed'],'execution inside anchor')
    for a,items in failures.items():
        demand(sorted(items)==sorted(match['decision'][a]['insufficient']),'coverage decision')
    return {p:dict(total=executed[p],inside=sum(active[p,s] for s in PERIODS),
                   missed=len(failures[p])) for p in 'ABC'}


def verify_contrasts(data,match):
    slices = defaultdict(dict)
    for r in data['composition']:
        key = r['a'],r['b'],r['part']
        demand(r['group'] not in slices[key],'duplicate group')
        slices[key][r['group']] = r
    keys = {(a,b,s) for a,b in PAIRINGS+[('N','REF')] for s in PERIODS}
    demand(set(slices)==keys,'contrast coverage')
    checked = 0
    for r in data['pairs']:
        a,b,part = key = r['a'],r['b'],r['part']
        keys.remove(key)
        demand(set(slices[key])=={'only_a','only_b','rank','common','carry'},'components')
        for metric in ('net','K','X'):
            value = float(r['delta_'+metric])
            demand(abs(float(r[metric+'_a'])-float(r[metric+'_b'])-value)<2e-12,'delta')
            if metric!='X':
                total = fsum(float(z[metric]) for z in slices[key].values())
                demand(abs(total-value)<2e-10,'decomposition')
            if a!='N' and metric!='net':
                ident = f'S6-01:{a}~{b}:{part}:{metric}'
                demand(match['decision'][a]['money'][ident] is (value>0)
                       and r['pass_'+metric]==('PASS' if value>0 else 'REJECT'),'decision sign')
                for grid,size,floor in [('B4',16,4),('B7',128,8 if part=='R1' else 16)]:
                    n,m = [float(r[f'{metric}_{grid}_{k}']) for k in ('n','nmax')]
                    demand(n.is_integer() and m.is_integer() and floor<=n<=m<=size,'sign masks')
                checked += 1
    demand(not keys and checked==36,'contrasts missing')
    return checked


def audit():
    s6(TRIAL)
    match = lines(read(HERE/'S6/pair_s601_01.jsonl',TRIAL))[-2]
    data = dict(published())
    return dict(calls=0,summary=SUMMARY,proof=TRIAL,code=digest(read(HERE/'audit_s601_support.py')),
                groups=len(data['support']),centers=verify_support(data,match),
                contrasts=verify_contrasts(data,match))


if __name__=='__main__':
    print(json.dumps(audit(),sort_keys=True))

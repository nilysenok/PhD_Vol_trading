"""Integrity checks, requested incidence of signs on evaluated rows, no new model."""
from pathlib import Path
import math
from collections import Counter, defaultdict
import hashlib,csv,gzip
from experiment import OUT,ROOT,sha,dump
from core import RULES,BASE,CONTRASTS,NAMES

def rows(file):
    with gzip.open(OUT/(file+'.csv.gz'),'rt') as fp:
        yield from csv.DictReader(fp)
def key(x):return x['branch'],x['block'],x['h'],x['ticker'],x['date']

def check():
    for m in ['frozen','manifest']:
        entries=list(rows(m))
        for r in entries:
            path=(OUT/r['file']) if m=='frozen' else (ROOT/r['path'])
            assert sha(path.read_bytes())==r['sha'],path
        print('SHA',m,len(entries))
    print('Labels',Counter(r['status'] for r in rows('labels')))
    print('Proofs',Counter(r['proof'] for r in rows('proofs')))
    certainty=Counter()
    for r in rows('certificates'):
        assert int(r['radius'])*int(r['lower'])>=int(r['res_l1'])
        certainty[r['exact']]+=1
    print('certified solutions, exact fallback flags',certainty)
    status=Counter()
    for r in rows('rounding'):
        for rule in BASE:status[r[rule]]+=1
    print('certified output methods',status)
    slope={(r['branch'],r['block'],r['h'],r['ticker'],r['g'],r['k']):r for r in rows('slopes')}
    index={r['branch']+'|'+r['block'] for r in rows('decision')}
    assert len(index)==18
    direction=Counter()
    eligibility=Counter()
    names=defaultdict(set)
    items=Counter()
    total=0
    for f,c,m,y in zip(*(rows(v) for v in ['forecasts','codes','mu','labels'])):
        assert key(f)==key(c)==key(m)==key(y)
        total+=1
        for rule in BASE:
            assert f[rule]==f['E'+c[rule]]
            assert float(f['L'+rule])==max(float(m[rule]),min(float(f[r]) for r in ['E5','E22','E63']))
        if y['status']!='ok':continue
        main=key(f)[:3]
        items[main]+=1
        for k in '123':
            if c['vz'+k]=='1':
                r=slope[(*key(c)[:4],c['g'],k)]
                direction[(*main,k,'n')]+=1
                direction[(*main,k,'same')]+=int(r['direction']=='True')
        for pair in CONTRASTS:
            a,b=pair.split('/')
            k=b[-1] if a.endswith('H') else a[-1]
            if f[a]!=f[b] and c['active']=='1' and c['vz'+k]=='1' and ('T' not in b or c['vt'+k]=='1'):
                eligibility[main,pair]+=1;names[main,pair].add(f['ticker'])
    print('queries',total,'evaluated',sum(items.values()))
    ds=[]
    for b in sorted(items):
        for k in '123':
            n=direction[(*b,k,'n')];hit=direction[(*b,k,'same')]
            ds.append(dict(branch=b[0],block=b[1],h=b[2],k=k,n=n,hit=hit,fraction=hit/n if n else None))
            if b[1].isdigit():print('direction',b,k,n,hit)
    ledger=list(rows('R14_EARLY_LEDGER'))
    n=Counter(r['kind'] for r in ledger)
    assert n==dict(loss=450,contrast=324,name=612)
    for r in ledger:
        main=(r['branch'],r['block'],r['h'])
        pair=r['rule']
        assert r['attempts']==str(int(r['kind']=='loss')) and r['full_openings']==r['test2019_openings']=='0'
        if r['kind']=='contrast':
            assert int(r['eligible_rows'])==eligibility[main,pair]
            assert int(r['eligible_names'])==len(names[main,pair])
            assert abs(float(r['m17'])-float(r['P'])-float(r['J']))<1e-12
            if r['block'].isdigit():
                print(r['block'],pair,*(format(float(r[k]),'.7g') for k in ('m17','J','within','mse_mu','eligible_gain','concentration','without_largest') if r[k]),r['eligible_names'],r['wins'],r['status'])
    print('ledger PASS',n)
    dump(OUT,'directions',ds)
    print('directions SHA',sha((OUT/'directions.csv.gz').read_bytes()))

if __name__=='__main__':check()

"""Secondary frozen-output audit after the authorized offline run. No raw-data access."""
from experiment import OUT,ROOT,sha
from core import PAIRS,REQUIRED,BASE,CONTRASTS
from collections import Counter,defaultdict
import csv,gzip
from math import isclose,fsum
def rows(name):
    with gzip.open(OUT/(name+'.csv.gz'),'rt') as f:
        yield from csv.DictReader(f)

def index(r):
    return r['branch'],r['block'],r['h'],r['ticker'],r['date']

def check():
    for t in ('frozen','manifest'):
        n=0
        for r in rows(t):
            path=OUT/r['file'] if t=='frozen' else ROOT/r['path']
            assert sha(path.read_bytes())==r['sha'],path
            n+=1
        print('SHA',t,n)
    byblock=list(rows('by_block'));assert len(byblock)==72
    for name in ('forecasts','mu','codes','rounding'):
        expected={(r['branch'],r['block']):int(r['rows']) for r in byblock if r['file']==name}
        assert Counter((r['branch'],r['block']) for r in rows(name))==expected
    cert=Counter()
    for r in rows('certificates'):
        assert int(r['radius'])*int(r['lower'])>=int(r['res_l1'])
        assert int(r['intercept_bound'])>=int(r['intercept_error'])
        cert[r['exact']]+=1
    print('certificates exact flags',cert)
    pr=Counter()
    for r in rows('rounding'):
        pr.update(r[k] for k in BASE)
    print('rounding',pr)
    print('proofs',Counter(r['proof'] for r in rows('proofs')))
    support={}
    for r in rows('support'):
        key=(r['branch'],r['block'],r['ticker'],r['rule'])
        assert key not in support
        support[key]=r
    mass=defaultdict(list)
    for r in rows('weights'):
        assert r['date']<r['tp']
        for k in BASE:
            key=(r['branch'],r['block'],r['ticker'],k)
            if r[k]:mass[key].append((int(r['g']),float(r[k])))
    for key,r in support.items():
        if int(r['n'])<22:assert key not in mass; continue
        w=mass[key]
        assert len(w)==int(r['n']) and sum(v>0 for g,v in w)==int(r['positive'])
        for target,actual in [(r['n'],fsum(v for g,v in w)),
                (r['mass_neg'],fsum(v for g,v in w if g<0)),(r['mass_pos'],fsum(v for g,v in w if g>0)),
                (r['ess'],len(w)**2/fsum(v*v for g,v in w)),(r['max_share'],max(v for g,v in w)/len(w))]:
            assert isclose(float(target),actual,abs_tol=1e-12,rel_tol=1e-12)
    print('weight checks',len(support))
    changes=Counter();eligible=Counter();valid_names=defaultdict(set);evaluated=Counter()
    n=0
    for f,c,m,y in zip(*(rows(v) for v in ['forecasts','codes','mu','labels'])):
        assert index(f)==index(c)==index(m)==index(y)
        n+=1
        for k in BASE:
            assert f[k]==f['E'+c[k]]
            assert float(f['C'+k])==max(float(m[k]),min(float(f[p]) for p in ['E5','E22','E63']))
        evaluated[y['status']]+=1
        if y['status']!='ok':continue
        for pair in CONTRASTS:
            p,q=pair.split('/')
            key=(*index(f)[:3],pair)
            i,j=p[-1],q[-1]
            changed=f[p]!=f[q]
            changes[key]+=int(changed)
            if c['active'+i]==c['active'+j]==c['diff'+i+j]=='1':
                eligible[key]+=1
                if changed:valid_names[key].add(f['ticker'])
    print('query status',n,evaluated)
    ledger=list(rows('R15A_EARLY_LEDGER'))
    cnt=Counter(r['kind'] for r in ledger)
    assert cnt==dict(loss=234,contrast=216,name=408)
    for r in ledger:
        assert r['attempts']==str(int(r['kind']=='loss')) and r['full_openings']==r['test2019_openings']=='0'
        if r['kind']=='contrast':
            key=(*index(dict(r,date=''))[:3],r['rule'])
            assert int(r['changed_rows'])==changes[key]
            assert int(r['eligible_rows'])==eligible[key]
            assert int(r['eligible_names'])==len(valid_names[key])
            assert isclose(float(r['m17']),float(r['P'])+float(r['J']),abs_tol=1e-12,rel_tol=1e-12)
            if r['block'].isdigit():
                print(r['block'],r['rule'],*(format(float(r[k]),'.7g') for k in ['m17','J','within','mse_mu','eligible_gain','concentration','without_largest'] if r[k]),r['eligible_names'],r['wins'],r['status'])
    print('ledger PASS',cnt)
    statuses={(r['branch'],r['block'],r['rule']):r['status'] for r in ledger if r['kind']=='contrast'}
    order=['unavailable','insufficient_support','fail','pass']
    assert len(list(rows('decision')))==54
    for r in rows('decision'):
        assert r['status']==min((statuses[r['branch'],r['block'],pair] for pair in REQUIRED[r['mechanism']]),key=order.index)
    print('decisions PASS')
if __name__=='__main__':check()

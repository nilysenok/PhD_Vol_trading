"""Independent S6-02 check limited to 24 aggregate tables from the approved revision."""
import csv
from decimal import Decimal as D
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess

COMMIT = '2a896df1fe1f43d5cce2f6797238cdd470fd6f21'
PIN = 'bed00ea0952a77476ede35f2e60336e19ef79aacf10f870ff934ee2cc5de623d'
HERE = Path(__file__).resolve().parent
TICKERS = ('REF','ALL','N','MA','A','TT','BT','TZ','BZ','RC','C')
RIVALS = dict(A='MA',BT='TT',BZ='TZ',C='RC')
PARTS = ('R1','R2')


def blob(path, digest):
    raw = subprocess.check_output(['git','show',COMMIT+':docs/otchety/strategy40/S6/study02/'+path],cwd=HERE)
    if sha256(raw).hexdigest()!=digest:
        raise ValueError(path)
    return raw.decode()


def tables():
    a,b = map(json.loads,blob('summary01.jsonl',PIN).splitlines())
    assert a['calls']==b['calls']==0 and (a['event'],b['event'])==('START','SUCCESS')
    data = {}
    for key,pin in b['files'].items():
        assert key.replace('_','').isalnum()
        raw = blob('tables/'+key+'.csv',pin['sha'])
        data[key] = list(csv.DictReader(io.StringIO(raw)))
        assert len(data[key])==pin['rows']
    assert len(data)==24 and sum(map(len,data.values()))==20795
    return data


def coverage(t):
    key = lambda q:(q['center'],q['control'],q['part'],q['group'])
    support = {key(q):q for q in t['support']}
    assert len(support)==len(t['support'])==608
    required = set()
    for a,r in RIVALS.items():
        for b in ('ALL','N','REF',r):
            direct = b in ('REF','TT','TZ')
            for p in PARTS:
                for g in ('right','bought_right','left' if direct else 'both',
                          'bought_left' if direct else 'bought_inside'):
                    required.add((a,b,p,g))
    assert len(required)==128
    for k,v in support.items():
        n,d,s = [int(v[f]) for f in ('keys','dates','tickers')]
        assert max(d,s)<=n<=d*s and s<=17
        assert v['status']==('PASS' if d>=20 and s>=5 else 'INSUFFICIENT')
        assert v['mandatory']==str(k in required)
    assert required.issubset(support)
    assert all(support[k]['status']=='PASS' for k in required)
    mins = {}
    for c in RIVALS:
        z = [support[k] for k in required if k[0]==c]
        mins[c] = [min(int(v[f]) for v in z) for f in ('keys','dates','tickers')]
    return mins


def frontier(d):
    def dominates(a,b):
        return a!=b and all(x>=y for x,y in zip(a,b))
    return [k for k,v in d.items() if not any(dominates(w,v) for w in d.values())]


def total(t):
    maxdiff = D(0)
    count = 0

    def close(a,b):
        nonlocal maxdiff,count
        d = abs(D(a)-D(b))
        maxdiff = max(maxdiff,d)
        count += 1
        assert d<D('2e-12'),(a,b,d)

    scores = {q['p']:q for q in t['scores'] if q['view'] in ('primary','normalized_cut_fullraw')}
    ctrl = scores['CTRL']
    rank = {(TICKERS[int(q['i'])],q['p']):q for q in t['S']}
    days = {(q['p'],q['field'],q['key']):q for q in t['days']}
    assert len(days)==len(t['days']) and len(rank)==33
    goal,residual,flags = {},{},{}
    for i,name in enumerate(TICKERS):
        s = scores[name]
        r = days[name,'all','R']
        sh,annual,dd,pos = goal[name] = tuple(D(s[f]) for f in (
            'sharpe_ew','dohodnost_pct','prosadka_pct','dolya_pribylnyh_dnej_pct'))
        residual[name] = (D(r['xs'])*100/17,D(rank[name,'5']['k'])*100/17,dd,pos)
        tests = (sh>=D('1.5'),all(D(s[str(y)])>0 for y in range(2015,2022)),D(s['mera'])<=D(ctrl['mera']),
                 dd>=D(ctrl['prosadka_pct']),D(s['without_best5'])>=1,sh>=D('2.06'),annual>=D('3.70'),
                 dd>=D('-4.7'),pos>=D('61.4'))
        flags[name] = ''.join(str(int(v)) for v in tests)
        assert D(s['vhodov'])==D(r['buy'])
        for key in ('t','year','quarter','month','part','regime','vol','liq','phase','losses'):
            z = [v for (k,a,b),v in days.items() if k==name and a==key]
            for f in ('net','fee','rf','xs','gn','gi','b','dv'):
                close(sum(D(q[f]) for q in z),r[f])
        for line in (j for j in t['C'] if int(j['i'])==i):
            y = line['period']
            z = r if y=='R' else days[name,'year',y]
            for f in ('net','rf','xs','fee','u'):
                close(z[f],line[f])
            close(D(z['u'])*D('0.0005'),z['fee'])
            close(z['net'],sum(D(z[f]) for f in ('gn','gi','b','dv'))-D(z['fee']))
            close(D(z['net'])-D(z['rf']),z['xs'])
            close(D(line['gross'])-D(line['fee']),line['net'])
        for top in ('1','5','10'):
            q = rank[name,top]
            close(D(q['top'])+D(q['k']),r['net'])
            assert int(q['n'])==int(D(r['buy']))
        for key in ('year','quarter'):
            for (p,f,v),q in days.items():
                if p!=name or f!=key:
                    continue
                z = [r for r in t['ticker_'+key] if r['p']==name and r[key]==v]
                assert len(z)==len({r['t'] for r in z})==17
                close(sum(D(r['net']) for r in z),q['net'])
        for part in PARTS:
            z = [q for q in t['state'] if (q['path'],q['part'])==(name,part)]
            d = days[name,'part',part]
            assert sum(int(x['filled']) for x in z)==D(d['buy'])
            for q in z:
                assert int(q['filled'])<=int(q['selected'])<=int(q['allowed'])<=int(q['n'])
        for field in ('part','t','year','sign'):
            z = [q for q in t['trades'] if q['p']==name and q['field']==field]
            for f in ('net','fee','xs'):
                close(sum(D(x[f]) for x in z),r[f])
            close(sum(D(x['k']) for x in z),rank[name,'5']['k'])
    rows = {(q['a'],q['b'],q['part']):q for q in t['pairs']}
    assert len(rows)==len(t['pairs'])==38
    section_k = {}
    votes = {(f,x):[] for f in ('ALL','REF','N','own') for x in ('X','K')}
    for (a,b,p),q in rows.items():
        mixed = [r for r in t['composition'] if (r['a'],r['b'],r['part'])==(a,b,p)]
        assert len(mixed)==5
        for f in ('X','K','net'):
            x,y = D(q[f+'_a']),D(q[f+'_b'])
            close(x-y,q['delta_'+f])
            if f in ('K','net'):
                close(x-y,sum(D(e[f]) for e in mixed))
            for side,value in ((a,x),(b,y)):
                if f=='K':
                    close(section_k.setdefault((side,p),value),value)
                else:
                    close(value,D(days[side,'part',p]['xs' if f=='X' else 'net'])*100/17)
            if f=='net' or a not in RIVALS or b not in ('ALL','N','REF',RIVALS[a]):
                continue
            assert q['pass_'+f]==('PASS' if x>y else 'REJECT')
            votes['own' if b==RIVALS[a] else b,f].append('+' if x>y else '-' if x<y else '=')
        if p=='R1':
            for pct in ('1','5','10'):
                z = [r for r in t['V'] if (TICKERS[int(r['a'])],TICKERS[int(r['b'])],r['p'])==(a,b,pct)]
                assert len(z)==5
                for side,name in zip('ab',(a,b)):
                    close(sum(D(x['net_'+side]) for x in z),days[name,'all','R']['net'])
                    close(sum(D(x['k_'+side]) for x in z),rank[name,pct]['k'])
                    assert sum(int(x['out_'+side])+int(x['both']) for x in z)==int(rank[name,pct]['removed'])
    assert all(len(q)==8 for q in votes.values())
    signs = {k+f:''.join(q) for (k,f),q in votes.items()}
    return dict(gates=flags,goals=frontier(goal),residual=frontier(residual),votes=signs,comparisons=count,
                maxdiff=str(maxdiff),ref=tuple(map(str,residual['REF'])))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    source = tables()
    print(coverage(source))
    print(total(source))

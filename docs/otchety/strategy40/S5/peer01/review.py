"""Public R summaries only. No raw/timed source, saved positions, or strategy calls."""
from decimal import Decimal as D
import hashlib
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[2]/'S6'
DOC = ROOT/'study'
TAB = DOC/'tables'
COST = D('0.0005')
NAMES = ['REF','N','RA','A','UB','B','HC','C']
AREAS = ['R1','R2']
TARGET = {'sh':D('2.06'),'year':D('3.7'),'dd':D('-4.7'),'days':D('61.4')}
FIELDS = dict(sh='sharpe_ew',year='dohodnost_pct',dd='prosadka_pct',days='dolya_pribylnyh_dnej_pct',
              measure='mera',w5='without_best5',exposure='ekspoziciya_pct')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def money(data):
    peak = D('0')
    def equal(x,y):
        nonlocal peak
        peak = max(peak,abs(x-y))
        if abs(x-y)>D('2e-12'):
            raise ValueError([x,y])
    scores = {q['p']:q for q in data['scores'] if q['view'] in ('primary','normalized_cut_fullraw')}
    ctrl = scores['CTRL']
    checks = {}
    days = {(q['p'],q['field'],q['key']):q for q in data['days']}
    for i,name in enumerate(NAMES):
        s = scores[name]
        r = days[name,'all','R']
        flags = [D(s['sharpe_ew'])>=D('1.5'),all(D(s[str(y)])>0 for y in range(2015,2022)),
            D(s['mera'])<=D(ctrl['mera']),D(s['prosadka_pct'])>=D(ctrl['prosadka_pct']),
            D(s['without_best5'])>=1]
        goals = [D(s[FIELDS[k]])>=v for k,v in TARGET.items()]
        checks[name] = ''.join(str(int(v)) for v in flags+goals)
        assert D(s['vhodov'])==D(r['buy'])
        for key in ('t','year','quarter','month','part','regime','vol','liq','phase','losses'):
            z = [v for (k,a,b),v in days.items() if k==name and a==key]
            for f in ('net','fee','rf','xs','gn','gi','b','dv'):
                equal(sum(D(q[f]) for q in z),D(r[f]))
        c = [j for j in data['C'] if int(j['i'])==i]
        assert len(c)==8
        for line in c:
            y = line['period']
            z = days[name,'all','R'] if y=='R' else days[name,'year',y]
            for f in ('net','rf','xs','fee','u'):
                equal(D(z[f]),D(line[f]))
            equal(D(z['u'])*COST,D(z['fee']))
            equal(D(z['net']),sum(D(z[f]) for f in ('gn','gi','b','dv'))-D(z['fee']))
            equal(D(z['net'])-D(z['rf']),D(z['xs']))
        for top in [q for q in data['S'] if int(q['i'])==i]:
            equal(D(top['top'])+D(top['k']),D(r['net']))
        front, = [v for v in data['frontier'] if v['group']=='paths' and v['name']==name]
        for k,f in FIELDS.items():
            equal(D(front[k]),D(s[f]))
        equal(D(front['excess']),D(r['xs'])*100/17)
        tail, = [q for q in data['S'] if int(q['i'])==i and q['p']=='5']
        equal(D(front['k']),D(tail['k'])*100/17)
    lost,zeros,wins = 0,0,0
    for q in data['pairs']:
        a,b,p = q['a'],q['b'],q['part']
        for field in ('net','X','K'):
            delta = D(q[field+'_a'])-D(q[field+'_b'])
            equal(delta,D(q['delta_'+field]))
            if field in ('net','K'):
                pieces = [r for r in data['composition'] if (r['a'],r['b'],r['part'])==(a,b,p)]
                assert len(pieces)==5
                equal(delta,sum(D(e[field]) for e in pieces))
            if field in ('net','X'):
                key = 'net' if field=='net' else 'xs'
                for side,name in zip('ab',(a,b)):
                    equal(D(q[field+'_'+side]),D(days[name,'part',p][key])*100/17)
            if a!='N' and field!='net':
                assert q['pass_'+field]==('PASS' if delta>0 else 'REJECT')
                lost += int(delta<0)
                zeros += int(delta==0)
                wins += int(delta>0)
    return dict(checks=checks,negative=lost,zero=zeros,positive=wins,error=str(peak))


def support(rows):
    assert len(rows)==len({(r['center'],r['control'],r['part'],r['group']) for r in rows})==162
    status,counts = {},[0,0]
    for r in rows:
        a,b,p,k = [r[c] for c in ('center','control','part','group')]
        if b=='REF':
            required = {'filled_both','filled_changed'}
        elif b=='UB':
            required = {'left','right','bought_left','bought_right'}
        else:
            required = {'both','right'}
        assert (r['mandatory']=='True')==(k in required)
        n,d,t = [int(r[j]) for j in ('keys','dates','tickers')]
        assert n>=max(d,t) and n<=d*t and t<=17
        ok = d>=20 and t>=5
        assert (r['status']=='PASS')==ok
        if k in required:
            counts[int(ok)] += 1
            if not ok:
                status.setdefault(a+'/'+b+'_'+p,[]).append(f'{k}={n}/{d}/{t}')
    return dict(counts=counts,missing=status)


def above(rows,fields):
    result = {}
    for q in rows:
        out = {r['name'] for r in rows if all(D(r[k])>=D(q[k]) for k in fields)
               and any(D(r[k])>D(q[k]) for k in fields)}
        result[q['name']] = out
    return result


def frontier(rows):
    result = {}
    for group in ('centers','paths'):
        f = [r for r in rows if r['group']==group]
        for row in f:
            for k,goal in TARGET.items():
                assert abs(D(row[k])-goal-D(row['minus_'+k]))<=D('2e-12')
        for label,fields in (('goals',list(TARGET)),('residual',['days','dd','excess','k'])):
            expected = above(f,fields)
            for q in f:
                assert set(q['above_'+label].split())==expected[q['name']],(q['name'],label,expected[q['name']])
            result[group+'_'+label] = [k for k,v in expected.items() if not v]
    return result


def check():
    assert sha(DOC/'summary01.jsonl')=='1ad0796daa5de7d5a08c948b952ab30efd95b20624a37a14fbd937d22ed09000'
    assert sha(DOC/'pair01.jsonl')=='163630d00954256f148bfbb9d34688db1fdadd0db5ff6c683c366e0b554471dd'
    assert sha(DOC/'frontier.csv')=='328342b0c111d055634c36649fad5979144366889769c71fdb17b287257684ba'
    assert sha(ROOT/'SCREEN01.md')=='57106cb72f1ef64f0938407620d033cea23e7bd795680d3f0f76979bc8d64037'
    assert sha(ROOT/'CARD01.md')=='f34efb3e3ae6aef29f8912e02686fe569f242b0482609fe6620999183feef27b'
    digest = json.loads((DOC/'summary01.jsonl').read_text().splitlines()[-1])
    assert digest['event']=='SUCCESS' and digest['calls']==0
    data = {}
    for key,meta in digest['files'].items():
        p = TAB/(key+'.csv')
        assert sha(p)==meta['sha']
        data[key] = read(p)
        assert len(data[key])==meta['rows']
    assert len(data)==20
    data['frontier'] = read(DOC/'frontier.csv')
    assert len(data['pairs'])==20 and len(data['composition'])==100
    print(money(data))
    print(support(data['support']))
    print(frontier(data['frontier']))


if __name__=='__main__':
    check()

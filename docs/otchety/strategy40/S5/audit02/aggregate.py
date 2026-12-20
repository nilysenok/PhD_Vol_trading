"""Reconcile only SHA-bound aggregate JSONL reports, independently of the calculation engine."""
from decimal import Decimal as D
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
S5=HERE.parent
TEMP=S5.parents[3]/'data/run/strategy40/S5'
FIX={'cash':'7703b2b694ed057f335f7ca34336882720ed970c892c2cf6e04bcfc8dd2dc69b',
     'positive':'5df30a088e4b942424cfd4221968bdcf9d8608971b7d9d25348fcab057d62fc0',
     'matrix':'ccf47e4ef75f1f7ed1dcb5e7dfc5ae98dbe3a3e5030e6f068e8dcdf493890147'}
KEYS='slices hours ticker_year dd loss_pairs trades tail clock rights funds opportunity units dividends'
KEYS+=' scores risk moves differences composition previous availability votes intersections season delay'
KEYS+=' support exclusions funnel maxT search stage margins'
MAIN={'A':'AQ','B':'BU','C':'CW'}
FLOOR=dict(sh=D('1.28'),annual=D('1.8'),dd=D('-1.9'),days=D('57.8'))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read(path,pin):
    assert path.resolve(strict=True)==path and path.is_file() and path.stat().st_nlink==1
    raw=path.read_bytes()
    assert digest(raw)==pin
    return raw


def decode(raw):
    return json.loads(raw,parse_float=D)


def load(mode,sha):
    assert mode in (*FIX,'R') and re.fullmatch('[a-f0-9]{64}',sha)
    if mode!='R':
        assert sha==FIX[mode]
    root=S5/'report02' if mode=='R' else TEMP
    stem='published502_'+mode+'_01'
    a,b=map(decode,read(root/(stem+'.jsonl'),sha).splitlines())
    assert a['calls']==b['calls']==0 and (a['event'],b['event'])==('START','SUCCESS')
    assert a['scope']['mode']==mode and a['scope']['N']==(20672 if mode=='R' else None)
    assert set(b['files'])==set(KEYS.split())
    result={}
    for key,info in b['files'].items():
        raw=read(root/stem/(key+'.jsonl'),info['sha'])
        header,*chunks=map(decode,raw.splitlines())
        columns=header['columns']
        assert len(columns)==len(set(columns)) and len(raw)==info['bytes']
        assert all(1<=len(c)<=16 and all(len(r)==len(columns) for r in c) for c in chunks)
        result[key]=[dict(zip(columns,r)) for c in chunks for r in c]
        assert len(result[key])==info['rows']==header['rows']
    return result


def group(items,keys):
    result={tuple(q[k] for k in keys.split()):q for q in items}
    assert len(result)==len(items)
    return result


def direct(t):
    controls=dict(MAIN,BU='BK',CW='CK')
    groups=dict(A={'NO_RELATIVE'},B={'ALWAYS_HIGH','BELOW_RANGE'},C={'NEW_WEAK'},
                BU={'NOT_UPPER'},CW={'NOT_WEAK'})
    diff=group(t['differences'],'a b part')
    for prefix in ('','E_'):
        for idea,control in controls.items():
            a,b=prefix+idea,prefix+control
            for r in ('R1','R2'):
                flow=[q for q in t['funnel'] if (q['book'],q['part'])==(a,r)]
                v=diff[a,b,r]
                terms={'direct':D(0),'other':D(0),'night':D(0),'common':D(0)}
                for q in flow:
                    name='other'
                    if q['reason'] in groups[idea]:
                        name='direct'
                    elif q['reason']=='ACCEPT':
                        name='common'
                    terms[name]+=q['left_net']-q['right_net']
                terms['night']=sum(d['net'] for d in t['moves'] if d['night'] and
                                   (d['a'],d['b'],d['part'])==(a,b,r))
                yield a,b,r,v,terms


def compare(t,mode):
    maxdiff=D(0)
    checks=0
    def same(a,b):
        nonlocal maxdiff,checks
        delta=abs(D(a)-D(b))
        assert delta<D('2e-12'),(a,b,delta)
        maxdiff=max(delta,maxdiff)
        checks+=1
    scores={q['book']:q for q in t['scores']}
    assert len(scores)==20
    clock=group(t['clock'],'book part')
    s=group(t['slices'],'book group label')
    margin=group(t['margins'],'book')
    for k,q in scores.items():
        w=s[k,'total','R']
        assert w['buy']==q['trades'] and w['observations']==17*w['dates']
        assert q['gate_sh']==(q['sh']>=D('1.5')) and q['gate_w5']==(q['w5']>=D('0.7'))
        assert q['gate_positive']==all(q['sh_'+str(y)]>0 for y in range(2015,2022))
        for f,threshold in FLOOR.items():
            same(q[f]-threshold,margin[k,][f])
            assert (q[f]>=threshold)==q['target_'+f]
        if k!='REF118':
            rivals=[z for p,z in scores.items() if z['family']==q['family'] and p!=k]
            above={z['book'] for z in rivals if all(z[f]>=q[f] for f in FLOOR) and any(z[f]>q[f] for f in FLOOR)}
            assert len(above)==q['dominated'] and above==set(filter(None,q['superior'].split(',')))
        for key in ('year','month','quarter','t','part','regime','vol','liq','sync','losses'):
            z=[e for (a,b,_),e in s.items() if (a,b)==(k,key)]
            for f in ('net','gn','gi','b','dv','rf','xs','fee','u'):
                same(sum(e[f] for e in z),w[f])
        for r in ('R1','R2'):
            v=clock[k,r]
            item=s[k,'part',r]
            same(v['k'],v['entry_net']-v['entry_out'])
            same(v['reduced'],v['net']-v['financial_out'])
            same(v['clean'],v['net']-v['forced']-v['open_day'])
            same(v['x'],item['xs'])
            same(v['net'],item['net'])
            same(v['net']-v['funding'],v['x'])
        same(sum(clock[k,r]['k']-clock[k,r]['reduced'] for r in ('R1','R2')),0)
        same(w['fee'],w['u']*D('0.0005'))
        same(w['net'],w['gn']+w['gi']+w['b']+w['dv']-w['fee'])
        for year in range(2015,2022):
            rows=[u for u in t['ticker_year'] if u['book']==k and u['year']==str(year)]
            assert len({u['t'] for u in rows})==len(rows)==17
            for f in ('net','xs','fee'):
                same(sum(u[f] for u in rows),s[k,'year',str(year)][f])
        if k.startswith('E_') and k!='E_REF':
            day=k[2:]
            same(sum(e['net'] for e in t['composition'] if e['book']==day),
                 w['net']-s['E_REF','total','R']['net']-s[day,'total','R']['net'])
    for item in t['differences']:
        a,b,r=item['a'],item['b'],item['part']
        for field in ('net','x','k','clean','fee','reduced'):
            same(item['xs' if field=='x' else field],sum(clock[a,p][field]-clock[b,p][field] for p in
                 (('R1','R2') if r=='R' else (r,))))
        same(item['gross']-item['fee'],item['net'])
        if r=='R':
            same(sum(u['net'] for u in t['moves'] if (u['a'],u['b'])==(a,b)),item['net'])
    for a,b,r,v,terms in direct(t):
        same(terms['common'],0)
        same(sum(terms.values()),v['entry_net'])
        same(sum(terms.values())-v['transfer'],v['net'])
        same(v['net']-v['rf'],v['xs'])
    absent=zero=0
    for table,n in (('support',36),('exclusions',738)):
        assert len(t[table])==n
        for row in t[table]:
            passed=True
            for x in ('yes_','no_'):
                def size(var): return row[x+'matched_'+var]
                assert max(size('dates'),size('tickers'))<=size('n')<=size('dates')*size('tickers')
                passed &= size('dates')>=20 and size('tickers')>=5
            assert passed==(row['status']=='SUPPORTED')
            if row['weight']==0:
                assert all(row[k] is None for k in ('num','den','sign','contrast'))
                absent+=1
            else:
                r=Fraction(int(row['num']),int(row['den']))
                assert float(r)==float(row['contrast']) and (r>0)-(r<0)==row['sign']
                zero+=int(r==0)
    masks=group(t['search'],'book masks')
    assert len(masks)==6
    for count in (128,16):
        h=0
        for j,q in enumerate(sorted([masks[k,count] for k in MAIN],key=lambda q:q['n'])):
            h=min(count,max(h,q['n']*(3-j)))
            same(q['holm']*count,h)
            same(q['raw']*count,q['n'])
            same(q['maxT']*count,q['nmax'])
            if mode=='R':
                same(q['search'],min(1,q['raw']*20672))
            else:
                assert q['search'] is None
    return dict(checks=checks,absent=absent,zero=zero,max_diff=str(maxdiff),
                rows=sum(map(len,t.values())),tables=len(t))


def run(version):
    assert re.fullmatch('[0-9]{2}',version)
    with (HERE/('synthetic'+version+'.jsonl')).open('x') as out:
        def log(status,**data):
            print(json.dumps(dict(event=status,calls=0,**data),sort_keys=True),file=out,flush=True)
        log('START',source=digest(Path(__file__).read_bytes()),pairs=FIX)
        try:
            for mode,pin in FIX.items():
                result=compare(load(mode,pin),mode)
                log('PAIR',mode=mode,**result)
                print(mode,result)
        except BaseException as e:
            log('ERROR',reason=repr(e))
            raise
        log('SUCCESS')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    run(sys.argv[1])

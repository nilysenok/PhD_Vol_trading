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
FIX=dict(cash='9899194c678c7940ce9fcd16b4c64eb77f70c4ea05b13f55f555e4b8d22aeec0',
         positive='367267dcf7427a17686f407bedec3dd4a575f3e7147d7df84c3112fc834b7d56',
         matrix='e9d85b427378e1e5bac28510baa031867f489ca8b0ed2251fbef8ed0288ff0ea')
KEYS='slices hours ticker_year dd loss_pairs trades tail clock rights funds opportunity units dividends'
KEYS+=' scores risk moves differences composition windows shapes states components amplitude attrition intersections season delay'
KEYS+=' support exclusions funnel maxT search stage margins dominance'
MAIN={'A':'AT','B':'BI','C':'CX'}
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
    root=S5/'report04' if mode=='R' else TEMP
    stem='published504_'+mode+'_01'
    a,b=map(decode,read(root/(stem+'.jsonl'),sha).splitlines())
    assert a['calls']==b['calls']==0 and (a['event'],b['event'])==('START','SUCCESS')
    assert a['scope']['mode']==mode and a['scope']['N']==(20796 if mode=='R' else None)
    assert set(b['files'])==set(KEYS.split())
    assert b['graph']=='AGREE'
    result={}
    for key,info in b['files'].items():
        raw=read(root/stem/(key+'.jsonl'),info['sha'])
        header,*chunks=map(decode,raw.splitlines())
        columns=header['columns']
        assert len(columns)==len(set(columns)) and len(raw)==info['bytes']
        assert all(1<=len(c)<=max(16,math.ceil(header["rows"]/499)) and all(len(r)==len(columns) for r in c) for c in chunks)
        result[key]=[dict(zip(columns,r)) for c in chunks for r in c]
        assert len(result[key])==info['rows']==header['rows']
    return result


def group(items,keys):
    result={tuple(q[k] for k in keys.split()):q for q in items}
    assert len(result)==len(items)
    return result


def edges(t,mode):
    rows=group(t['dominance'],'a b')
    assert len(rows)==288
    books=group(t['scores'],'book')
    axes=('sh','annual','dd','days')
    for (a,b),entry in rows.items():
        assert a!=b and a.startswith('E_')==b.startswith('E_') and 'REF118' not in (a,b)
        assert books[a,]['family']==books[b,]['family']
        for who in ('author','independent'):
            gaps=[Fraction(entry[who+'_'+k]) for k in axes]
            if who=='author':
                exact=[Fraction(float(books[b,][k]))-Fraction(float(books[a,][k])) for k in axes]
                assert gaps==exact
            assert entry['edge']==(min(gaps)>=0 and max(gaps)>0)
            for k,v in zip(axes,gaps):
                assert -v==Fraction(rows[b,a][who+'_'+k])
                assert entry['sign_'+k]==(v>0)-(v<0)


def compare(t,mode):
    maxdiff=D(0)
    checks=0
    def same(a,b):
        nonlocal maxdiff,checks
        delta=abs(D(a)-D(b))
        assert delta<D('2e-12'),(a,b,delta)
        maxdiff=max(delta,maxdiff)
        checks+=1
    edges(t,mode)
    scores={q['book']:q for q in t['scores']}
    assert len(scores)==26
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
    outcomes(t,same,s,clock)
    assert len(t['differences'])==174
    for item in t['differences']:
        a,b,r=item['a'],item['b'],item['part']
        for field in ('net','x','k','clean','fee','reduced'):
            same(item['xs' if field=='x' else field],sum(clock[a,p][field]-clock[b,p][field] for p in
                 (('R1','R2') if r=='R' else (r,))))
        group_name='total' if r=='R' else 'part'
        left,right=[s[i,group_name,r] for i in (a,b)]
        def change(k):
            return left[k]-right[k]
        for field in ('gn','gi','dv','u','rf','exp','forced','open_day'):
            same(item[field],change(field))
        same(item['gross'],sum(change(k) for k in ('gn','gi','b','dv')))
        same(item['gross']-item['fee'],item['net'])
        same(item['net']-item['rf'],item['xs'])
        same(item['entry_net']-item['transfer'],item['net'])
        shifts=[q for q in t['moves'] if (q['a'],q['b'])==(a,b) and (r=='R' or q['part']==r)]
        same(sum(q['net'] for q in shifts),item['entry_net'])
        if r=='R':
            same(sum(u['net'] for u in t['moves'] if (u['a'],u['b'])==(a,b)),item['net'])
    absent=zero=0
    for table,n in (('support',100),('exclusions',2050)):
        assert len(t[table])==n
        for row in t[table]:
            conditional(row)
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
    omissions=group(t['exclusions'],'book part excluded')
    status=group(t['support'],'book part')
    names={q['t'] for q in t['ticker_year']}
    assert len(names)==17 and len(status)==100
    for book,p in status:
        years=set(map(str,range(2015,2019) if p=='R1' else range(2019,2022)))
        assert {k for a,r,k in omissions if a==book and r==p}==names|years
    omissions_check(t,same,status)
    flags=group(t['stage'],'book part')
    assert len(flags)==12
    both=group(t['differences'],'a b part')
    for (book,p),q in flags.items():
        def good(k):
            d=both[book,k,p]
            return min(d['net'],d['xs'],d['clean'])>0 and d['k']>=0
        stage_row(book,p,q,status,clock,good)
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
                same(q['search'],min(1,q['raw']*20796))
            else:
                assert q['search'] is None
    disagreed=sum(q['agreement']==False for q in t['support'])
    extra=sum(q['agreement']==False for q in t['exclusions'])
    if mode=='matrix':
        assert all(q['status']=='SUPPORTED' for q in t['support']) and (disagreed,extra)==(38,740)
    if mode in ('cash','positive'):
        assert absent==2150
    return dict(changed=disagreed,omission_changed=extra,checks=checks,absent=absent,zero=zero,max_diff=str(maxdiff),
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


def conditional(row):
    """Contrast of actual contracts, fresh additions and exact sums, before rounding."""
    valid=row['weight']>0
    assert row['weight']>=row['common'] and valid==(row['common']>0)
    for side in ('yes_', 'no_'):
        assert row['weight']<=row[side+'matched_n']<=row[side+'raw_n']
        if row[side+'raw_n']:
            assert 1.-row[side+'matched_n']/row[side+'raw_n']==float(row[side+'loss'])
        else:
            assert row[side+'loss'] is None
    for field in ('num','den','sign','exact_sign','fresh_sign','agreement','contrast','prefix_yes',
                  'prefix_no','within_no','within_yes','fresh_num','fresh_den','exact_num','exact_den'):
        assert (row[field] is not None)==valid
    if not valid:
        return
    def read(prefix):
        p,q=map(int,(row[prefix+'num'],row[prefix+'den']))
        assert q>0 and math.gcd(p,q)==1 and (p>0)-(p<0)==row[prefix+'sign']
        return Fraction(p,q)
    contract=read('')
    fresh=read('fresh_')
    exact=read('exact_')
    assert row['agreement']==(row['sign']==row['fresh_sign']==row['exact_sign'])
    assert contract-fresh==Fraction(row['prefix_yes'])-Fraction(row['prefix_no'])
    assert fresh-exact==Fraction(row['within_yes'])-Fraction(row['within_no'])


def outcomes(t,same,s,clock):
    """Reconstruct counts in entry and settlement periods from independent margins."""
    assert len(group(t['components'],'book'))==12
    assert len(group(t['states'],'prefix part t stage bits'))==128
    for q in t['components']:
        k=q['book']
        residual=Fraction(int(q['num']),int(q['den']))
        assert 0<=q['changed']<=q['prefix']<=q['common']==s['E_'+k,'total','R']['buy']
        assert q['common']==s[k,'total','R']['buy']+s['E_REF','total','R']['buy']
        assert abs(residual)<=Fraction(2,10**12) and q['maximum']<=D('2e-12')
        match=[z for z in t['composition'] if z['book']==k]
        assert all(z['alone']==z['combined'] for z in match)
        same(sum(z['net'] for z in match),-D(residual.numerator)/residual.denominator/17)
        def combined(field):
            return s['E_'+k,'total','R'][field]-s[k,'total','R'][field]-s['E_REF','total','R'][field]
        same(combined('xs')+combined('rf'),0)
        assert combined('exp')<=D('2e-12') and combined('rf')<=D('2e-12')
        for col in ('gn','gi','b','dv','net','fee','u'):
            same(s['E_'+k,'total','R'][col],s[k,'total','R'][col]+s['E_REF','total','R'][col])
    assert sum(q['n'] for q in t['windows'])==62084
    for p in ('R1','R2'):
        for slot in (16,32):
            def get(label):
                return [q for q in t[label] if q['part']==p and q['t']==slot]
            n=sum(q['n'] for q in get('windows') if q['state']=='Q')
            assert sum(q['n'] for q in get('opportunity') if q['book']=='Q' and q['rule']=='ELIGIBLE')==n
            for i,k in enumerate('ABC'):
                shape=[q for q in get('shapes') if q['branch']==k]
                assert sum(q['n'] for q in shape)==n
                for prefix in ('','E_'):
                    tally=sum(q['n'] for q in get('states') if q['prefix']==prefix and
                              q['stage']=='SIGNAL' and q['bits'][i]=='1')
                    assert tally==sum(q['n'] for q in shape if q['accepted'])
                    actual=sum(q['n'] for q in get('states') if q['prefix']==prefix and
                               q['stage']=='FILLED' and q['bits'][i]=='1')
                    assert actual==sum(q['paid'] for q in get('delay') if q['book']==prefix+k)
            for k in ('Q','T','E_Q','E_T'):
                amounts=[q for q in get('amplitude') if q['book']==k]
                assert sum(q['bought'] for q in amounts)==sum(q['paid'] for q in get('delay') if q['book']==k)
                for q in amounts:
                    same(q['fee'],(D(q['bought'])+q['closed'])/17/2001)
                    if q['bought']:
                        factor=D(q['bought'])*2000/2001/17/10000
                        same(q['net_bp']*factor,q['net'])
                        same(q['gross_bp']*factor,q['net']+q['fee'])
                    else:
                        assert q['gross_bp'] is q['net_bp'] is None
    for k in ('Q','T'):
        for p in ('R1','R2'):
            rows=[u for u in t['amplitude'] if u['book']==k and u['part']==p]
            same(sum(x['net'] for x in rows),clock[k,p]['entry_net'])


def stage_row(book,p,q,status,clock,good):
    prefix,k=book[:-1],book[-1]
    require={'A':['A'],'B':['B','B_N','B_acc'],'C':['C','C_L','C_H']}[k]
    controls={'A':['AT'],'B':['BI','BN','BA'],'C':['CX','CL','CH']}[k]+['T','Q']
    a=[status[prefix+i,p] for i in require]
    v=status[book,p]
    assert (q['sign'],q['fresh'],q['exact'],q['agreement'])==tuple(v[x] for x in
        ('sign','fresh_sign','exact_sign','agreement'))
    available=[x for x in a if x['status']=='SUPPORTED']
    assert len(available)==q['sufficient'] and len(a)==q['eligible']
    state='POSITIVE'
    if any(not x['agreement'] for x in available):
        state='UNSTABLE'
    if len(available)<len(a):
        state='INSUFFICIENT'
    if any(x['sign']<=0 for x in available):
        state='REJECT'
    assert state==q['required']
    bad=[i for i in [prefix+c for c in controls]+(['E_REF'] if prefix else []) if not good(i)]
    assert ','.join(bad)==q['failed'] and (not bad)==q['money']
    assert good(prefix+controls[0])==q['primary'] and q['evening']==(good('E_REF') if prefix else None)
    assert q['day']==(min(clock[k,p]['net'],clock[k,p]['x'])>0)


def omissions_check(t,same,status):
    buckets={}
    for q in t['ticker_year']:
        p='R1' if int(q['year'])<2019 else 'R2'
        for label in ('*',q['year'],q['t']):
            for col in ('net','xs'):
                key=q['book'],p,label,col
                buckets[key]=buckets.get(key,D(0))+q[col]
    for q in t['exclusions']:
        p=q['part']
        for field in ('net','xs'):
            def remain(k):
                return buckets[k,p,'*',field]-buckets[k,p,q['excluded'],field]
            same(q[field],remain(q['a'])-remain(q['b']))
    for (k,p),q in status.items():
        cuts=[x for x in t['attrition'] if (x['book'],x['part'])==(k,p)]
        flow=[x for x in t['funnel'] if (x['book'],x['part'])==(k,p)]
        assert all(x['n']==x['common']+x['lost'] for x in cuts)
        assert sum(x['n'] for x in flow)==sum(x['n'] for x in t['windows'] if x['part']==p and x['t']==16)
        for side,tag,label in [(1,'yes_','ACCEPT'),(0,'no_','EXCLUDE')]:
            assert q[tag+'raw_n']==sum(x['n'] for x in flow if x['reason']==label)
            assert q[tag+'raw_n']==sum(x['n'] for x in cuts if x['side']==side)
            assert q[tag+'matched_n']==sum(x['common'] for x in cuts if x['side']==side)
        for field in ('a','d'):
            if q['weight']:
                assert float(q[field+'_gap'])==float(q[field+'_yes'])-float(q[field+'_no'])
            else:
                assert q[field+'_gap'] is q[field+'_yes'] is q[field+'_no'] is None


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    run(sys.argv[1])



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
FIX=dict(cash='3ae066b7c848d393add277592ec8b677ab33fe27138d846da64fd668a74f01c2',
         positive='25d4a122f864804e0a03f81cd6751cefb1fcfba49cc13b8f93a107ade1603b2f',
         matrix='c873e9879a9d9b3ebde257faf245c56dd0e7e18041bcef41ecec979f31efa5ef')
KEYS='slices hours ticker_year dd loss_pairs trades tail clock rights funds opportunity units dividends'
KEYS+=' scores risk moves differences composition windows shapes states components reserve attrition intersections season delay'
KEYS+=' support exclusions funnel maxT search stage margins dominance'
MAIN={'A':'MA','B':'MB','C':'M'}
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
    root=S5/'report05' if mode=='R' else TEMP
    stem='published505_'+mode+'_01'
    a,b=map(decode,read(root/(stem+'.jsonl'),sha).splitlines())
    assert a['calls']==b['calls']==0 and (a['event'],b['event'])==('START','SUCCESS')
    assert a['scope']['mode']==mode and a['scope']['N']==(20888 if mode=='R' else None)
    assert set(b['files'])==set(KEYS.split())
    assert b['graph']==('COORDINATE_DISAGREEMENT' if mode=='matrix' else 'AGREE')
    assert b['coordinates']==(4 if mode=='matrix' else 0) and b['edge_changes']==0
    assert b['used']<=16*2**20 and b['total']<=64*2**20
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
    mismatch={}
    for (a,b),entry in rows.items():
        assert a!=b and a.startswith('E_')==b.startswith('E_') and 'REF118' not in (a,b)
        assert books[a,]['family']==books[b,]['family']
        for who in ('author','independent'):
            gaps=[Fraction(entry[who+'_'+k]) for k in axes]
            if who=='author':
                exact=[Fraction(float(books[b,][k]))-Fraction(float(books[a,][k])) for k in axes]
                assert gaps==exact
            assert not entry['changed'] and entry['edge']==entry[who+'_edge']==(min(gaps)>=0 and max(gaps)>0)
            for k,v in zip(axes,gaps):
                assert -v==Fraction(rows[b,a][who+'_'+k])
                assert entry[who+'_sign_'+k]==(v>0)-(v<0)
        changed=[k for k in axes if entry['author_sign_'+k]!=entry['independent_sign_'+k]]
        assert entry['axes']==','.join(changed)
        if changed:
            assert changed==['annual']
            mismatch[a,b]=(Fraction(entry['author_annual']),Fraction(entry['independent_annual']))
    special={}
    if mode=='matrix':
        u=Fraction(1,2**46)
        special={('A','B'):(u,0),('B','A'):(-u,0),('E_A','E_B'):(u,-u/2),('E_B','E_A'):(-u,u/2)}
    assert mismatch==special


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
    assert len(t['differences'])==216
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
    for table,n in (('support',88),('exclusions',1804)):
        assert len(t[table])==n
        for row in t[table]:
            conditional(row)
            absent+=int(row['weight']==0)
            zero+=int(row['sign']==0)
    omissions=group(t['exclusions'],'book part excluded')
    status=group(t['support'],'book part')
    names={q['t'] for q in t['ticker_year']}
    assert len(names)==17 and len(status)==88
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
        stage_row(book,p,q,status,clock,good,t)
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
                same(q['search'],min(1,q['raw']*20888))
            else:
                assert q['search'] is None
    disagreed=sum(q['agreement']==False for q in t['support'])
    extra=sum(q['agreement']==False for q in t['exclusions'])
    if mode=='matrix':
        assert all(q['status']=='SUPPORTED' for q in t['support'])
    if mode in ('cash','positive'):
        assert absent==1892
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
    """Integer ratios from published means. Signs are exact, even for one-sided zeros."""
    m=row['weight']
    sides=row['sides']
    assert sides==(4 if row['label'] in ('C_XX','C_YY') else 2)
    assert 0<=row['common']<=m and bool(m)==bool(row['common'])
    ok=True
    for i in range(sides):
        raw,kept=[tuple(row[f'{tag}{i}_{z}'] for z in ('n','dates','tickers')) for tag in ('raw','matched')]
        for n,d,p in (raw,kept):
            assert max(d,p)<=n<=d*p and p<=17
        assert m<=kept[0] and all(x>=y for x,y in zip(raw,kept))
        ok=ok and kept[1]>=20 and kept[2]>=5
    assert (row['status']=='SUPPORTED')==ok
    for k in ('means','contrasts','contrast','agreement','prefix','within','sign','fresh','exact'):
        assert (row[k] is None)==(m==0)
    if not m:
        return
    vals=[list(map(Fraction,x)) for x in json.loads(row['means'])]
    assert len(vals)==sides and all(len(v)==3 for v in vals)
    for k,i in (('prefix',0),('within',1)):
        assert [x[i]-x[i+1] for x in vals]==list(map(Fraction,json.loads(row[k])))
    delta=json.loads(row['contrasts'])
    pairs=[(1,0)] if sides==2 else [(3,1),(3,2),(3,0),(3,2,1,0)]
    assert len(delta)==len(pairs)
    for terms,d in zip(pairs,delta):
        out=[]
        for j,g in enumerate(d['ratios']):
            n,r=map(int,g)
            assert math.gcd(n,r)==1 and r>0 and [str(n),str(r)]==g
            val=vals[terms[0]][j]-vals[terms[1]][j]
            if len(terms)==4:
                val+=vals[0][j]-vals[1][j]
            assert n==val.numerator and r==val.denominator
            out.append((n>0)-(n<0))
        assert len(out)==3 and d['signs']==out and d['agreement']==(len(set(out))==1)
    assert [row[k] for k in ('sign','fresh','exact')]==delta[0]['signs']
    assert row['agreement']==all(z['agreement'] for z in delta)
    assert float(row['contrast'])==float(Fraction(*map(int,delta[0]['ratios'][0])))


def omissions_check(t,same,status):
    for (book,p),q in status.items():
        cuts=[x for x in t['attrition'] if (x['book'],x['part'])==(book,p)]
        assert all(x['total']==x['common']+x['excluded'] for x in cuts)
        for i in range(q['sides']):
            for col,k in [('raw','total'),('matched','common')]:
                assert sum(x[k] for x in cuts if x['side']==i)==q[f'{col}{i}_n']
    assert sum(q['required'] for q in status.values())==40


def stage_row(book,p,q,status,clock,good,t):
    pre,k=book[:-1],book[-1]
    require={'A':['A','A_O'],'B':['B','B_O'],'C':'C_M C_L C_RX C_RY C_DX C_DY'.split()}[k]
    controls={'A':'N MA OA M','B':'N MB OB M','C':'N M L CP CH'}[k].split()
    a=[status[pre+i,p] for i in require]
    v=a[0]
    assert all(x['required'] for x in a)
    assert all(q[x]==v[x] for x in ('sign','fresh','exact','agreement'))
    available=[x for x in a if x['status']=='SUPPORTED']
    assert len(available)==q['sufficient'] and len(a)==q['eligible']
    assert q['underpowered']==','.join(i for i,x in zip(require,a) if x not in available)
    state='POSITIVE'
    if any(not x['agreement'] for x in available):
        state='UNSTABLE'
    if len(available)<len(a):
        state='INSUFFICIENT'
    if any(x['sign']<=0 for x in available):
        state='REJECT'
    assert state==q['required']
    bad=[i for i in [pre+c for c in controls]+(['E_REF'] if pre else []) if not good(i)]
    assert ','.join(bad)==q['failed'] and (not bad)==q['money']
    assert good(pre+MAIN[k])==q['primary'] and q['evening']==(good('E_REF') if pre else None)
    assert q['day']==(min(clock[k,p]['net'],clock[k,p]['x'])>0)
    needed='X' if k=='A' else 'Y' if k=='B' else 'XY'
    z=[x for x in t['states'] if x['book']==book and x['part']==p and x['state'] in needed]
    assert len(z)==len(needed)
    available=[x for x in z if x['dates']>=20 and x['stocks']>=5]
    assert q['retry']==('REJECT' if any(x['net']<=0 for x in available) else
                        'POSITIVE' if len(available)==len(z) else 'INSUFFICIENT')


def cash_rows(ledger,reserves,fills):
    for kind in ('FIRST','AGAIN','NIGHT'):
        subset=lambda a:[q for q in a if q['kind']==kind]
        x,y,z=map(subset,(ledger,reserves,fills))
        for field in ('n','accepted'):
            assert sum(q[field] for q in x)==sum(q[field] for q in y)
        assert sum(q['daylight'] for q in x)==(0 if kind=='NIGHT' else sum(q['n'] for q in z))
        assert sum(q['wanted'] for q in y)==sum(q['n'] for q in z)
        for q in y:
            assert 0<=q['strict']<=q['wanted']<=q['accepted']<=q['n']
            assert q['strict']+q['wanted_lost']+q['own_denial']==q['wanted']
            assert 0<=q['wanted_lost']<=q['first_lost']<=q['n']
            assert 0<=q['reserve_denied']<=q['accepted'] and 0<=q['need_full']<=q['accepted']
            if kind=='AGAIN':
                assert q['state'] in ('X','Y','-')
                assert q['eligible']+q['first_lost']==(q['n'] if q['state']!='-' else 0)
                assert q['own_denial']+q['strict']<=q['eligible']
            else:
                assert q['state']=='-' and q['eligible']==q['first_lost']==0
            if q['strict']==0:
                assert q['retained_net']==0
            assert bool(q['need_full'])==bool(q['full_deficit'])
            assert bool(q['reserve_denied'])==bool(q['reserve_deficit'])


def outcomes(t,same,s,clock):
    states=group(t['states'],'book part state')
    assert len(states)==96 and sum(q['n'] for q in t['windows'])==31042*6
    tail=group(t['tail'],'book top')
    for day in 'N M MA MB OA OB A B L CP CH C'.split():
        for p in ('R1','R2'):
            for col in ('gn','gi','b','dv','net','fee','u'):
                same(s['E_'+day,'part',p][col],s[day,'part',p][col]+s['E_REF','part',p][col])
            for pre in ('','E_'):
                name=pre+day
                for state in ('X','Y'):
                    q=states[name,p,state]
                    assert q['supported']==(q['dates']>=20 and q['stocks']>=5)
                    assert max(q['dates'],q['stocks'])<=q['n']<=q['dates']*q['stocks']
                    assert (q['n']==0)==(q['unit'] is None)==(q['hurdle'] is None)
                    if q['n']:
                        nominal=D(q['n'])*2000/2001/17/10000
                        same(q['unit']*nominal,q['net'])
                        same(q['hurdle']*nominal,q['fee'])
                        same(q['net']+q['fee'],q['gross'])
                    if day=='N' or day in ('MA','OA','A') and state=='Y' or day in ('MB','OB','B') and state=='X':
                        assert q['n']==0
                    subset=[r for r in t['components'] if (r['book'],r['part'],r['kind'],r['state'])==
                            (name,p,'AGAIN',state)]
                    assert q['n']==sum(r['n'] for r in subset)
                    same(q['net'],sum(r['net'] for r in subset))
                extra=sum(states[name,p,j]['net'] for j in ('X','Y'))
                same(extra,clock[name,p]['entry_net']-clock[pre+'N',p]['entry_net'])
    for (name,p),q in clock.items():
        if name=='REF118':
            continue
        def get(table):
            return [r for r in t[table] if (r['book'],r['part'])==(name,p)]
        ledger,reserves,fills=map(get,('delay','reserve','components'))
        cash_rows(ledger,reserves,fills)
        assert sum(r['n'] for r in fills)==q['n']
        same(sum(r['net'] for r in fills),q['entry_net'])
        same(sum(r['removed'] for r in fills),q['entry_out'])
        same(sum(r['k'] for r in fills),q['k'])
        if name!='E_REF':
            count=sum(r['chosen'] for r in t['windows'] if r['part']==p)
            for k in ('FIRST','AGAIN'):
                assert sum(r['n'] for r in ledger if r['kind']==k)==count
    for q in t['differences']:
        if q['part']!='R':
            continue
        a,b=q['a'],q['b']
        moves=[r for r in t['moves'] if (r['a'],r['b'])==(a,b)]
        for pct in (1,5,10):
            for key,side in zip((a,b),'ab'):
                assert sum(f[f'out_{side}_{pct}'] for f in moves)==tail[key,pct]['n']
            same(sum(f[f'out_unique_{pct}']+f[f'out_common_{pct}'] for f in moves),
                 tail[a,pct]['removed']-tail[b,pct]['removed'])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    run(sys.argv[1])

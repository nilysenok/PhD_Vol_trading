"""Reconcile only SHA-bound aggregate JSONL reports, independently of the calculation engine."""
from decimal import Decimal as D
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import os
import shutil
from collections import Counter
from datetime import datetime,timezone
import sys

HERE=Path(__file__).resolve().parent
S5=HERE.parent
TEMP=S5.parents[3]/'data/run/strategy40/S5'
FIX={"cash":"189c022e295594f6cf84831637e511945c502eeb93f445a59a58000209d4e084","positive":"f7a092d6dafbe8e775671dc15c3ad5fca67b2aca66106b6e379fb0d0186e6ea7","matrix":"51a170d2fbc97a41aa8d41fdeea9d71a9c0f1f179673515d59c25d710848d78f"}
KEYS='slices hours ticker_year dd loss_pairs trades tail clock rights funds opportunity units dividends'
KEYS+=' scores risk moves differences composition windows shapes stages components reserve attrition intersections season delay'
KEYS+=' support exclusions funnel maxT path gap timing barriers adjustment stage fronts'
MAIN=dict(A='TA',B='BY',C='TC')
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


def load(mode,sha,prior):
    assert mode in FIX and sha==FIX[mode]
    root=TEMP
    stem='published506_'+mode+'_01'
    a,b=map(decode,read(root/(stem+'.jsonl'),sha).splitlines())
    assert a['calls']==b['calls']==0 and (a['event'],b['event'])==('START','SUCCESS')
    assert a['scope']['mode']==mode and a['scope']['trial']==('02' if mode=='matrix' else '01')
    assert a['scope']['round']=='S506' and a['scope']['N'] is None
    assert set(b['files'])==set(KEYS.split()) and len(b['files'])==38
    assert b['graph']=='AGREE' and b['coordinates']==b['edge_changes']==0
    assert b['used']==prior+b['charged']<=16*2**20 and b['total']==6922240+b['used']<=64*2**20
    assert set(a['code'])=={'export.py','FORMAT.md','cuts.py','test_cuts_s506.py'}
    for name,pin in a['code'].items():
        read(S5/'report06'/name,pin)
    result={}
    assert {q.name for q in (root/stem).iterdir()}=={k+'.jsonl' for k in b['files']}
    for key,info in b['files'].items():
        raw=read(root/stem/(key+'.jsonl'),info['sha'])
        header,*chunks=map(decode,raw.splitlines())
        columns=header['columns']
        assert len(columns)==len(set(columns)) and len(raw)==info['bytes']
        assert all(1<=len(c)<=max(16,math.ceil(header["rows"]/499)) and all(len(r)==len(columns) for r in c) for c in chunks)
        result[key]=[dict(zip(columns,r)) for c in chunks for r in c]
        assert len(result[key])==info['rows']==header['rows']
    return result,b['used']


def group(items,keys):
    result={tuple(q[k] for k in keys.split()):q for q in items}
    assert len(result)==len(items)
    return result


def edges(t,mode):
    rows=group(t['fronts'],'a b')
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
    return sum(int(q['edge']) for q in rows.values())


def compare(t,mode):
    maxdiff=D(0)
    checks=0
    def same(a,b):
        nonlocal maxdiff,checks
        delta=abs(D(a)-D(b))
        assert delta<D('2e-12'),(a,b,delta)
        maxdiff=max(delta,maxdiff)
        checks+=1
    n_edges=edges(t,mode)
    scores={q['book']:q for q in t['scores']}
    assert len(scores)==26
    clock=group(t['clock'],'book part')
    s=group(t['slices'],'book group label')
    for k,q in scores.items():
        w=s[k,'total','R']
        assert w['buy']==q['trades'] and w['observations']==17*w['dates']
        assert q['gate_sh']==(q['sh']>=D('1.5')) and q['gate_w5']==(q['w5']>=D('0.7'))
        assert q['gate_positive']==all(q['sh_'+str(y)]>0 for y in range(2015,2022))
        for f,threshold in FLOOR.items():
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
    assert len(t['differences'])==186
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
    for table,n in (('support',80),('exclusions',1640)):
        assert len(t[table])==n
        for row in t[table]:
            conditional(row)
            absent+=int(row['weight']==0)
            zero+=int(row['sign']==0)
    omissions=group(t['exclusions'],'book part excluded')
    status=group(t['support'],'book part')
    names={q['t'] for q in t['ticker_year']}
    assert len(names)==17 and len(status)==80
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
    masks=group(t['adjustment'],'book masks')
    assert len(masks)==6
    for count in (128,16):
        h=0
        for j,q in enumerate(sorted([masks[k,count] for k in MAIN],key=lambda q:q['n'])):
            h=min(count,max(h,q['n']*(3-j)))
            same(q['holm']*count,h)
            same(q['raw']*count,q['n'])
            same(q['maxT']*count,q['nmax'])
            assert q['search'] is q['N'] is None
    disagreed=sum(q['agreement']==False for q in t['support'])
    extra=sum(q['agreement']==False for q in t['exclusions'])
    if mode=='matrix':
        for table,expected in [('support',(38,34,8)),('exclusions',(792,622,226))]:
            signals=Counter((q['sign'],q['fresh'],q['exact']) for q in t[table])
            assert all(q['status']=='SUPPORTED' for q in t[table])
            assert signals=={(k,0,0):n for k,n in zip((1,-1,0),expected)}
        assert disagreed+extra==1486 and zero==234 and not absent
    if mode in ('cash','positive'):
        assert absent==1720
    return dict(edges=n_edges,changed=disagreed,omission_changed=extra,checks=checks,absent=absent,zero=zero,max_diff=str(maxdiff),
                rows=sum(map(len,t.values())),tables=len(t))


def conditional(row):
    """Integer ratios from published means. Signs are exact, even for one-sided zeros."""
    m=row['weight']
    sides=row['sides']
    assert sides==2 and row['cells']>=row['common']
    assert 0<=row['common']<=m and bool(m)==bool(row['common'])
    ok=True
    for i in range(sides):
        raw,kept=[tuple(row[f'{tag}{i}_{z}'] for z in ('n','dates','tickers')) for tag in ('raw','matched')]
        for n,d,p in (raw,kept):
            assert max(d,p)<=n<=d*p and p<=17
        assert bool(kept[0])==bool(m) and m<=kept[0] and all(x>=y for x,y in zip(raw,kept))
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
    pairs=[(1,0)]
    assert len(delta)==len(pairs)
    for terms,d in zip(pairs,delta):
        out=[]
        for j,g in enumerate(d['ratios']):
            n,r=map(int,g)
            assert math.gcd(n,r)==1 and r>0 and [str(n),str(r)]==g
            val=vals[terms[0]][j]-vals[terms[1]][j]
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
    assert sum(q['required'] for q in status.values())==44


def stage_row(book,p,q,status,clock,good,t):
    pre,k=book[:-1],book[-1]
    require={'A':'A_T A_H A_G','B':'B_Y B_F B_T B_G','C':'C_T C_L C_H C_G'}[k].split()
    controls={'A':'Q TA AH GA','B':'Q TB BY GB','C':'Q TC GC'}[k].split()
    a=[status[pre+i,p] for i in require]
    assert all(x['required'] for x in a)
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
    assert q['day_fills']==clock[k,p]['n'] and q['control']==pre+MAIN[k]
    names=[book]+[pre+i for i in controls]+(['E_REF'] if pre else [])
    assert q['no_fills']==','.join(i for i in names if not clock[i,p]['n'])
    assert q['unstable']==','.join(i for i,x in zip(require,a) if x['weight'] and not x['agreement'])
    score,=[x for x in t['scores'] if x['book']==book]
    gates=[score['gate_'+i] for i in ('sh','positive','w5','dd','measure')]
    assert q['reference']==(None if None in gates else sum(gates))
    assert q['target']==sum(score['target_'+i] for i in FLOOR)
    primary,=[v for v in t['differences'] if (v['a'],v['b'],v['part'])==(book,q['control'],p)]
    for col in ('net','x','k','clean','gross'):
        assert q[col]==primary['xs' if col=='x' else col]


def count(rows,field='n'):
    return sum(x[field] for x in rows)


def calendar(t):
    totals={}
    labels='calendar own_e own_f core_e core_f prior opening prefix local ban'.split()
    steps=group(t['funnel'],'part step')
    assert len(steps)==20 and len(group(t['windows'],'part ticker'))==34
    assert len(group(t['opportunity'],'book part'))==24
    group(t['barriers'],'part mask')
    for p in ('R1','R2'):
        window=[q for q in t['windows'] if q['part']==p]
        masks=[q for q in t['barriers'] if q['part']==p]
        n=count(window)
        assert len(window)==17 and n==count(masks)
        assert all(q['n']==n//17 and q['free12']+q['ban']==q['seen12'] for q in window)
        assert all(0<=q['mask']<1024 for q in masks)
        left=n
        for i,k in enumerate(labels):
            x=steps[p,i]
            failed=[q for q in masks if q['mask']&(1<<i)]
            lost=[q for q in failed if (q['mask']&((1<<i)-1))==0]
            left-=count(lost)
            assert (x['cause'],x['total'],x['failures'],x['lost'],x['left'])==(k,n,count(failed),count(lost),left)
        assert count(window,'ban')==steps[p,9]['failures']
        assert left==sum(q['n'] for q in masks if not q['mask'])
        totals[p]=(n,left)
        for k in ('opening','extension','recovery','confirm','passage','depth','grid','abc'):
            assert left==sum(q['n'] for q in t['gap'] if q['part']==p and q['key']==k)
        for q in t['opportunity']:
            if q['part']==p:
                assert q['n']==n and q['permitted']<=left and q['tickers']==17 and q['dates']*17==n
    assert sum(x[0] for x in totals.values())==31042
    return totals


LEGS='gap pre_open first hour wait_break confirm queue'.split()


def shapes(t,same,totals):
    rows=group(t['shapes'],'book part side weighted')
    assert len(rows)==320
    for q in t['support']:
        a,p=q['book'],q['part']
        losses={r['cause']:r['n'] for r in t['stages'] if (r['book'],r['part'])==(a,p)}
        n,ready=totals[p]
        assert losses.get('INPUT',0)==n-ready
        assert sum(v for k,v in losses.items() if k not in ('zero','fixed'))==n
        sample=q['raw0_n']+q['raw1_n']
        assert losses.get('SAMPLE',0)==sample
        assert max(losses.get('zero',0),losses.get('fixed',0))<=sample
        for i in range(2):
            for weighted in (True,False):
                z=rows[a,p,i,weighted]
                assert z['n']==q[('matched' if weighted else 'raw')+str(i)+'_n']
                same(z['mass'],q['weight'] if weighted else z['n'])
                for field in [*LEGS,'net','before','closing','same_o','same_p','wait_minutes']:
                    assert (z[field] is None)==(z['n']==0)
                    same(z[field+'_mass'],z['mass'])
                if z['n']:
                    same(z['before'],sum(z[k] for k in LEGS))
                    same(z['wait_minutes'],10)
                    if weighted:
                        ratio=Fraction(json.loads(q['means'])[i][0])
                        same(z['net'],D(float(ratio))*D(float(Fraction(2000,2001))))
                for field in ('holding','hold_minutes','missed','hit_minutes'):
                    assert (z[field] is None)==(z[field+'_mass']==0)
                    assert 0<=z[field+'_mass']<=z['mass']+D('2e-12')


def cash_rows(ledger,reserves,fills):
    for kind in ('DAY','NIGHT'):
        x,y,z=([q for q in table if q['kind']==kind] for table in (ledger,reserves,fills))
        assert count(x)==count(y) and count(x,'accepted')==count(y,'accepted')
        assert count(y,'wanted')==count(z)==count([r for r in x if r['sale']!='NOT_FILLED'])
        for q in y:
            group_x=[r for r in x if r['reason']==q['reason']]
            assert count(group_x)==q['n'] and count(group_x,'accepted')==q['accepted']
            assert q['wanted']==count([r for r in group_x if r['sale']!='NOT_FILLED'])
            assert 0<=q['strict']<=q['wanted']<=q['accepted']<=q['n']
            assert 0<=q['denied']==q['wanted']-q['strict']<=q['reserve_denied']<=q['accepted']
            assert q['reserve_denied']-q['denied']<=q['accepted']-q['wanted']
            assert 0<=q['need_full']<=q['accepted'] and bool(q['need_full'])==bool(q['full_deficit'])
            assert bool(q['reserve_denied'])==bool(q['reserve_deficit'])
            assert q['strict'] or not q['retained_net']
        for q in z:
            assert count([r for r in x if r['sale']==q['sale']])==q['n']


def chronology(paths,times,same):
    assert count(paths)==count(times)
    for r in paths:
        for field in [*LEGS,'closing','before','net','positive','holding']:
            n=0 if field=='holding' and r['sale']=='RIGHT_EDGE' else r['n']
            assert n==r[field+'_n'] and (r[field+'_sum'] is None)==(n==0)
        same(r['before_sum'],sum(r[k+'_sum'] for k in LEGS))
        assert (r['early']==0 or r['early']==1)
    for r in times:
        for k,same_price,lag in [('at_start','same_o','opening_minutes'),('at_core','same_p','prev_minutes')]:
            assert r[lag+'_n']==r['n'] and bool(r[k])==(r[lag+'_sum']==0)
            assert not r[k] or r[same_price]
        assert r['wait_minutes_n']==r['n'] and r['wait_minutes_sum']==10*r['n']
        assert r['hold_minutes_n']==r['missed_n']
    assert count(paths,'holding_n')==count(times,'hold_minutes_n')
    assert count([r for r in paths if r['early']])==count([r for r in times if not r['at_start']])


def outcomes(t,same,s,clock):
    totals=calendar(t)
    shapes(t,same,totals)
    opportunities=group(t['opportunity'],'book part')
    for (name,p),q in clock.items():
        if name=='REF118':
            continue
        def get(table):
            return [r for r in t[table] if (r['book'],r['part'])==(name,p)]
        ledger,reserves,fills=map(get,('delay','reserve','components'))
        cash_rows(ledger,reserves,fills)
        assert count(fills)==q['n']==count(get('rights'),'fills')==count(get('funds'))
        assert count(ledger)==count(get('rights'))
        assert count([x for x in get('funds') if x['buy']])==count(reserves,'strict')
        for field,target in [('net','entry_net'),('removed','entry_out'),('k','k')]:
            same(count(fills,field),q[target])
        for item in fills:
            same(item['net']+item['fee'],item['gross'])
            same(item['net']-item['removed'],item['k'])
        buys=[r for r in fills if r['kind']=='DAY']
        day=name.removeprefix('E_')
        assert count([r for r in ledger if r['kind']=='DAY'])==(
            0 if day=='REF' else opportunities[day,p]['permitted'])
        paths,times=get('path'),get('timing')
        assert count(paths)==count(buys)
        chronology(paths,times,same)
        same(count(paths,'net_sum')/D(17),count(buys,'net'))
    tail=group(t['tail'],'book top')
    for q in t['differences']:
        if q['part']!='R':
            continue
        a,b=q['a'],q['b']
        moves=[r for r in t['moves'] if (r['a'],r['b'])==(a,b)]
        for pct in (1,5,10):
            for key,side in zip((a,b),'ab'):
                assert count(moves,f'out_{side}_{pct}')==tail[key,pct]['n']
            same(sum(f[f'out_unique_{pct}']+f[f'out_common_{pct}'] for f in moves),
                 tail[a,pct]['removed']-tail[b,pct]['removed'])


def run(version):
    if not __debug__ or version!='01' or TEMP.resolve()!=TEMP:
        raise ValueError('synthetic audit 01 only')
    path=HERE/'synthetic01.jsonl'
    def pins():
        return {k:digest((HERE/k).read_bytes()) for k in ('aggregate.py','test_audit_s506.py')}
    code=pins()
    with path.open('x') as out:
        def log(event,**fields):
            row=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(row,sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',code=code,publications=FIX)
        try:
            prior=n=0
            for mode,pin in FIX.items():
                assert shutil.disk_usage(TEMP).free>(9*1024+256+64)*2**20
                frames,prior=load(mode,pin,prior)
                result=compare(frames,mode)
                assert (result['rows'],result['edges'])==dict(cash=(14751,0),positive=(15638,44),
                                                            matrix=(20257,134))[mode]
                n+=result['rows']
                log('PAIR',mode=mode,**result)
                print(mode,result,flush=True)
            assert n==50646 and prior==7393280 and pins()==code and out.tell()<16384
        except BaseException as e:
            log('ERROR',reason=repr(e)[:800])
            raise
        log('SUCCESS',files=114,rows=n,release=prior,study_and_release=6922240+prior)
    print(digest(path.read_bytes()))


if __name__=='__main__':
    run(*sys.argv[1:])

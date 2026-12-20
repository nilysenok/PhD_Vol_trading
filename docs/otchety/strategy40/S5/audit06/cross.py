"""Arithmetic of the S5 04–06 review. No access to files or execution engines."""
from collections import defaultdict
from decimal import Decimal as D
from fractions import Fraction
from hashlib import sha256
import json

DAY={4:'Q T AT A BA BI BN B CH CX CL C',5:'N M MA OA A MB OB B L CP CH C',6:'Q TA AH GA A TB BY GB B TC GC C'}
MATCH={4:('AT','BI','CX'),5:('MA','MB','M'),6:('TA','BY','TC')}
TARGET=dict(sh=D('1.28'),annual=D('1.8'),dd=D('-1.9'),days=D('57.8'))
DATES={'R1':1008,'R2':757,'R':1765}
UNIT=D.from_float(float(Fraction(2000,2001)))
RAW='net exp rf xs gn gi b dv u fee forced open_day'.split()
COUNTS='buy sell active present dates observations'.split()
BY_ENTRY='entry_net entry_out carry_net k reduced clean n'.split()
TERMS='n active exp net gross fee xs k entry_net carry_net'.split()


def names(n):
    day=DAY[n].split()
    return ('REF118','E_REF',*day,*('E_'+k for k in day))


def ratio(a,b):
    return D(a)/D(b) if b>0 else None


def units(q):
    return ratio(q*170000,UNIT) if q is not None else None


def per(q):
    return units(ratio(q['entry_net'],q['n']))


def normalize(a,b,f):
    return min(a['exp'],b['exp'])*(D(a[f])/a['exp']-D(b[f])/b['exp']) if min(a['exp'],b['exp'])>0 else None


def delta(a,b):
    return {f:a[f]-b[f] for f in TERMS}


def contrast(a,b,check):
    """The symmetric identity uses entry cohorts. Calendar net retains its own transfer."""
    d=delta(a,b)
    check(d['entry_net']-d['carry_net'],d['net'])
    check(d['gross']-d['fee'],d['net'])
    x,y=[ratio(t['entry_net'],t['n']) for t in (a,b)]
    freq,rate=None,None
    if None not in (x,y):
        freq=d['n']*(x+y)/2
        rate=(a['n']+b['n'])*(x-y)/2
        check(freq+rate,d['entry_net'])
    return dict(**d,n1=a['n'],n0=b['n'],r1=units(x),r0=units(y),frequency=freq,rate=rate,
                adj=normalize(a,b,'net'),adjx=normalize(a,b,'xs'),
                e1=a['exp'],e0=b['exp'],common=min(a['exp'],b['exp']))


def unique(items,keys):
    m={tuple(r[k] for k in keys.split()):r for r in items}
    assert len(m)==len(items)
    return m


def key_equal(rows):
    omit={'book','family','superior','dominated'}
    def comparable(x):
        if type(x) in (D,int):
            return str(Fraction(x))
        return x
    vector=[{k:comparable(v) for k,v in row.items() if k not in omit} for row in rows]
    return sha256(json.dumps(vector,sort_keys=True,allow_nan=False).encode()).hexdigest()


def aggregate(n,t,check):
    """Recover full and period-specific statements from three sources per round."""
    scores=unique(t['scores'],'book')
    by=unique(t['clock'],'book part')
    slices=unique(t['slices'],'book group label')
    assert set(scores)=={(k,) for k in names(n)}
    assert len(by)==52 and {k[0] for k in slices}==set(names(n))
    indexed=defaultdict(list)
    for (k,g,r),v in sorted(slices.items()):
        indexed[k,g].append(v)
    out={}
    for k in names(n):
        score=scores[k,]
        legs=[by[k,p] for p in ('R1','R2')]
        full={q:sum(b[q] for b in legs) for q in BY_ENTRY}
        axes={f:D(score[f]) for f in TARGET}
        assert all(score['target_'+f]==(x>=TARGET[f]) for f,x in axes.items())
        parts={}
        for p,dates in DATES.items():
            w=slices[k,'total' if p=='R' else 'part',p]
            q=full if p=='R' else by[k,p]
            assert w['dates']==dates and w['observations']==17*dates and w['buy']==q['n']
            assert 0<=w['active']<=w['observations'] and 0<=w['exp']<=dates
            check(w['fee'],D('0.0005')*w['u'])
            check(w['net']+w['fee'],sum(w[f] for f in ('gn','gi','b','dv')))
            check(w['xs'],w['net']-w['rf'])
            check(q['entry_net']-q['carry_net'],w['net'])
            check(q['entry_net']-q['entry_out'],q['k'])
            check(q['clean'],w['net']-w['forced']-w['open_day'])
            if p=='R':
                check(q['carry_net'],0)
                check(q['reduced'],q['k'])
                assert w['buy']==score['trades']
            else:
                check(q['net'],w['net'])
                check(q['x'],w['xs'])
                check(q['fee'],w['fee'])
            period=dict((f,w[f]) for f in RAW+COUNTS)
            period.update((f,q[f]) for f in BY_ENTRY)
            period.update(gross=w['net']+w['fee'],load=w['exp']*100/dates)
            period['unit']=per(period) if k!='REF118' else ratio(period['entry_net']*170000,period['n'])
            parts[p]=period
        years=indexed[k,'year']
        months=indexed[k,'month']
        assert [x['label'] for x in years]==list(map(str,range(2015,2022)))
        assert len(months)==84 and len(indexed[k,'t'])==17
        for group in ('year','quarter','month','part','t'):
            for f in RAW+COUNTS[:4]:
                check(sum(x[f] for x in indexed[k,group]),parts['R'][f])
        for p in DATES:
            for tag,group in [('year',years),('month',months)]:
                v=[x for x in group if p=='R' or (p=='R1')==(x['label']<'2019')]
                check(sum(x['net'] for x in v),parts[p]['net'])
                parts[p][tag]=[sum(x['net']>0 for x in v),sum(x['net']==0 for x in v),len(v)]
                parts[p][tag+'_gross']=sum(x['net']+x['fee']>0 for x in v)
        groups=[v for (book,_),items in sorted(indexed.items()) if book==k for v in items]
        out[k]=dict(name=f'{n:02d}/{k}',raw=k,family='ref' if k=='REF118' else
                    'combined' if k.startswith('E_') else 'day',round=n,parts=parts,
                    targets=sum(axes[f]>=TARGET[f] for f in axes),**axes,
                    gates=sum(score['gate_'+f] for f in ('sh','positive','dd','measure','w5')),
                    data=key_equal([score,*legs,*groups]))
    return out


def compare(n,records,check):
    """Do not treat the first purchase in round 05 as an additional attempt."""
    for p in DATES:
        section={k:q['parts'][p] for k,q in records.items()}
        for name,c in zip('ABC',MATCH[n]):
            prefix=dict(round=n,part=p,book=name)
            for pre in ('','E_'):
                base=pre+name
                for role,control in [('direct',c),('broad',DAY[n].split()[0])]:
                    yield dict(prefix,role=role,source=base,other=pre+control,
                               **contrast(section[base],section[pre+control],check))
            joint=contrast(section['E_'+name],section['E_REF'],check)
            a,b=section[name],section[c]
            yield dict(prefix,role='evening',source='E_'+name,other='E_REF',**joint)
            yield dict(prefix,role='composition',source='E_'+name,other='E_REF+'+name,
                       **delta(joint,a))
            if n==5:
                for pre in ('','E_'):
                    add=[delta(section[pre+i],section[pre+'N']) for i in [name,c]]
                    v=contrast(*add,check)
                    for f in TERMS:
                        check(v[f],section[pre+name][f]-section[pre+c][f])
                    yield dict(prefix,role='again',source=pre+name+'−'+pre+'N',
                               other=pre+c+'−'+pre+'N',**v)


def front(items):
    vectors=defaultdict(list)
    for row in items:
        vectors[tuple(row[f] for f in TARGET)].append(row['name'])
    return [names for v,names in vectors.items()
            if not any(w!=v and all(x>=y for x,y in zip(w,v)) for w in vectors)]


def overview(rows):
    matches=defaultdict(list)
    for q in rows:
        matches[q['data']].append(q['name'])
    families=[]
    for group in ('day','combined'):
        for scope in ('all','centres'):
            items=[q for q in rows if q['family']==group and (scope=='all' or
                   q['raw'].removeprefix('E_') in ('A','B','C','REF'))]
            best={}
            for f in TARGET:
                v=max(x[f] for x in items)
                best[f]=dict(value=v,gap=max(0,TARGET[f]-v),labels=[x['name'] for x in items if x[f]==v])
            families.append(dict(family=group,scope=scope,front=front(items),best=best,
                                 count=len(items),unique=len({r['data'] for r in items}),
                                 passed=sum(x['targets']==4 for x in items)))
    return dict(groups=families,distinct=len(matches),duplicates=[v for v in matches.values() if len(v)>1])

"""Independent composition checks for matched D and coverage of the planned groups."""
from collections import Counter,defaultdict
from decimal import Decimal as D
from peer605.sample import ORDER,require
from peer605.ratios import truth,exact

PARTS=('R1','R2')
BASE={'A':'AU AD AJ AF ALL REF'.split(),'B':'BU BJ BF ALL REF'.split(),
      'C':'CM CX CY CF CG CS ALL REF'.split()}
PRIMARY={(a,b,p) for a in BASE for b in BASE[a] for p in PARTS}
ORIENT=('all','minus','other','plus')
STAGES=('before','kept','lost','weighted')
METRICS=('mass','net','loss','buys')
NAMES='REF ALL AU AD AJ AF A BU BJ BF B CM CX CY CF CG CS C'.split()
STOCKS='AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()


class Checks:
    def __init__(self):
        self.worst=D(0)
        self.n=0

    def close(self,x,y,label):
        a,b=D(x),D(y)
        require(a.is_finite() and b.is_finite() and abs(a-b)<=D('2e-12'),f'{label} {x} {y}')
        self.n+=1
        self.worst=max(self.worst,abs(a-b))


def key(q):
    return q['a'],q['b'],q['part']


def groups():
    keys=set()
    for a,b,p in PRIMARY:
        names='left right bought_left bought_right' if b=='REF' else 'both right bought_inside bought_right'
        for label in names.split():
            keys.add((a,b,p,label))
        if (a,b,p) in ORDER:
            for label in ('D_left','D_right'):
                keys.add((a,b,p,label))
    for a in BASE:
        for p in PARTS:
            for label in ('right_plus','right_minus','buy_plus','buy_minus'):
                keys.add((a,'orientation',p,label))
    require(Counter(k[0] for k in keys)=={'A':64,'B':52,'C':84},'primary design')
    return keys


def coverage(t):
    target=groups()
    index={(q['center'],q['control'],q['part'],q['group']):q for q in t['support']}
    require(len(index)==len(t['support'])==948 and target<=index.keys(),'support keys')
    for k,q in index.items():
        d,s,n=[int(q[field]) for field in ('dates','tickers','keys')]
        require(0<=s<=17 and max(d,s)<=n<=s*d,'impossible support')
        require(truth(q['mandatory'])==(k in target),'mandatory '+repr(k))
        require(q['status']==('PASS' if d>=20 and s>=5 else 'INSUFFICIENT'),'support threshold '+repr(k))
    sections=[index[k] for k in target]
    return index,dict(mandatory=len(target),ok=sum(r['status']=='PASS' for r in sections),
                      dates=min(int(r['dates']) for r in sections),tickers=min(int(r['tickers']) for r in sections))


def side_check(rows,q,side,close):
    by={(r['stage'],r['orientation']):r for r in rows if r['side']==side}
    require(len(by)==16,'orientation fields')
    for stage in STAGES:
        overall=by[stage,'all']
        for field in METRICS:
            close(sum(D(by[stage,k][field]) for k in ORIENT[1:]),overall[field],stage+' '+field)
        total=D(overall['mass'])
        for k in ORIENT:
            row=by[stage,k]
            mass=D(row['mass'])
            if stage!='weighted':
                close(mass,row['buys'],'unweighted purchases')
            require(0<=mass<=total and int(row['papers'])<=17,'mass range')
            if not total:
                require(not row['share'] and not row['bp'],'unknown stage')
            else:
                close(mass/total,row['share'],'orientation share')
                close(10000*D(row['net'])/total,row['bp'],'basis point contribution')
            if mass:
                close(D(row['net'])/mass,row['mean'],'orientation mean')
            else:
                require(not row['mean'],'unknown mean')
    for k in ORIENT:
        for field in METRICS:
            close(D(by['kept',k][field])+D(by['lost',k][field]),by['before',k][field],'attrition '+field)
        for col in ('buys','dates','papers'):
            require(by['kept',k][col]==by['weighted',k][col],'survivors '+col)
    final=by['weighted','all']
    for col in ('buys','dates','papers'):
        require(final[col]==q[side+'_'+col],'weighted side '+col)
    close(final['mass'],q['weight'],'D mass')
    return final


def matched(t,check):
    close=check.close
    index,power=coverage(t)
    info=exact(t)
    sets=defaultdict(set)
    for v in t['sensitivity']:
        a,b,p=key(v)
        sets[a,b,p].add(v['skip'])
        for side in ('left','right'):
            n,d,s=(int(v[side+'_'+f]) for f in ('buys','dates','papers'))
            require(0<=int(v['weight'])<=n and max(d,s)<=n and s<=17,'coverage numbers')
            require(truth(v[side+'_enough'])==(d>=20 and s>=5),'sensitivity threshold')
    controls={key(r):r for r in t['sensitivity'] if r['skip']=='all'}
    values=[]
    for j,(a,b,p) in enumerate(ORDER):
        dates=range(2015,2019) if p=='R1' else range(2019,2022)
        require(sets[a,b,p]=={'all',*STOCKS,*map(str,dates)},'exclusion schedule')
        r=t['matched'][j]
        q=controls[a,b,p]
        require((r['a'],r['control'],r['part'])==key(q) and int(r['weight'])==int(q['weight']),
                'D control')
        rows=t['orientation'][j*32:j*32+32]
        for side,col in [('left','m1'),('right','m2')]:
            z=side_check(rows,q,side,close)
            if int(q['weight']):
                close(z['bp'],r[col],'weighted value')
            if (a,b,p) in PRIMARY:
                rec=index[a,b,p,'D_'+side]
                for x,y in [('keys','buys'),('dates','dates'),('tickers','papers')]:
                    require(int(rec[x])==int(q[side+'_'+y]),'matched support')
        if int(q['weight']):
            close(D(r['m1'])-D(r['m2']),r['D'],'mean difference')
            close(q['original'],r['D'],'sensitivity D')
            close(sum(D(r[k]) for k in ('gn','gi','b','dv'))-D(r['fee']),r['net'],'raw net')
            close(r['net'],r['D'],'D identity')
            close(D(r['net'])-D(r['rf']),r['xs'],'D funding')
        else:
            require(all(not r[k] for k in 'm1 m2 D gn gi b dv fee net rf xs'.split()),'empty mass')
        values.append([a,b,p,int(q['weight']),q['original_sign'],q['original']])
    return dict(power=power,signs=info,rows=values)

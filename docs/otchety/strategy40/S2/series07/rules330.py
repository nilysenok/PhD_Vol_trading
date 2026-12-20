"""One immutable previous-year decision per sector, hour and symbol."""
import json
from decimal import Decimal
import numpy as np
from k12dev import TEMP,HERE,sha
from book import SCENARIOS
from series06.rules291 import GROUP
from .at_open import mixed
from .orders import source,install,coverage,compare,VARIABLE,FILES as OLD
from .rules311 import pairs

FILES=(*OLD,'TRAIN330.json','rules311.py','../series06/rules291.py','../series06/rules276.py',
       '../rules81.py','../series04/verify_path.py')
GROUPS=[tuple('ABCTUV')]
PAIRS=list(zip('ABC','TUT',[0.]*3))
MATCH=False


def archives(cfg):
    name,=[k for k,v in SCENARIOS.items() if v==cfg]
    ref=json.loads((HERE/'series07'/'TRAIN330.json').read_text())
    def read(run,key,sc=name):
        path=TEMP/run/(sc+'.npz')
        assert sha(path)==ref[run][sc]
        with np.load(path) as data:
            return data[key]
    return dict(A=(read('r298a','B'),read('r298a','T')),
                B=(read('r311a','U'),read('r311a','B')),
                C=(read('r298a','T','base'),read('r298a','T','late')))


def settled(year,books):
    history={}
    for k,(a,b) in books.items():
        for label in ('day','j'):
            assert np.array_equal(a[label],b[label])
        both=(a['q']>0)&(b['q']>0)
        valid=both&(year[a['day']+a['sell']//54]==year[b['day']+b['sell']//54])
        sold=a['day']+a['sell']//54
        for y in np.unique(year[sold[valid]]):
            choose=valid&(year[sold]==y)
            history[k,int(y)+1]=(a[choose],b[choose])
    return history


def decision(history,k,year,j,h):
    if (k,year) not in history:
        return 0,0
    a,b=history[k,year]
    if k=='A':
        different=GROUP[a['j']]!=GROUP[j]
        return int(different.sum()),int((a['net']-b['net'])[different].sum())
    if k=='B':
        d=a['day']+a['sell']//54
        total=np.zeros(int(d.max())+1,np.int64)
        np.add.at(total,d,a['net']-b['net'])
        return len(a),int(np.sort(total[np.unique(d)])[:-3].sum())
    use=(a['j']!=j)&((a['buy']-10)//6==(h-10)//6)
    return int(use.sum()),sum(Decimal(str(y))>Decimal(str(x))*Decimal('1.005')
                              for x,y in zip(a['o'][use],b['o'][use]))


def prepare(p,k,r,cfg,earlier):
    d,j=r['day'],r['j']
    n,v=p.annual.get((k,d,j),(0,0))
    r['training'],r['result'],r['slot']=n,v,p.entries[k][d+p.first,j]
    r['effective']=int(k!='C' or n<10 or 5*v<n)
    r['short']=int(k=='V' or (k=='B' and n>=20 and v<=0))
    p.short=bool(r['short'])


def install_choices(p,src,h,slots):
    result=install(p,src,dict(A=slots,B=46,C=h,T=h,U=46,V=46))
    p.adjust,p.prepare=True,prepare
    p.execute=lambda p,k,i,j,o,q,cost,cfg,limit:62 if p.short else limit
    p.extra_fields.extend([('training','i4'),('result','i8'),('slot','i2'),('effective','i1'),('short','i1')])
    return result


def rules(p):
    p.src,p.h=source(p)
    return install_choices(p,p.src,p.h,p.h)


def trade(p,rules,cfg,groups):
    past=settled(p.days.year.to_numpy(),archives(cfg))
    p.annual={}
    slots=p.h.copy()
    memo={}
    for i,j in zip(*np.where(p.src.signal)):
        d=i-p.first
        for k in 'ABC':
            key=k,p.days[d].year,j,int(p.h[i,j])
            if key not in memo:
                memo[key]=decision(past,*key)
            n,v=p.annual[k,d,j]=memo[key]
            if k=='A' and n>=20 and v>0:
                slots[i,j]=46
    return mixed(p,install_choices(p,p.src,p.h,slots),cfg,groups)


def common_index(p,x,y):
    from .across import residual
    a,b=residual(p,x),residual(p,y)
    paid=np.minimum(x['debit'],y['debit'])
    diff=paid*(a/x['debit'].clip(min=1)-b/y['debit'].clip(min=1))
    return [np.nansum(diff[m]) for m in (x['day']<p.split,x['day']>=p.split)]


def detail(p,b,arr,cfg):
    extra={}
    for k,ref,_ in PAIRS:
        x,y=b[k],b[ref]
        z=extra[k]=pairs(p,x,y) if k=='B' else compare(p,x,y,cfg)
        changed=(x['q']!=y['q'])|((x['q']>0)&((x['buy']!=y['buy'])|(x['sell']!=y['sell'])))
        diff=x['net']-y['net']
        years=p.days.year.to_numpy()[x['day']]
        moves=[diff[years==yr].sum()/100 for yr in range(2015,2022)]
        z.update(annual=moves,without=sum(moves[2:])-max(moves[2:]),
                 actions=[(changed&(years==yr)).sum() for yr in range(2015,2022)],
                 changes=[(m&changed).sum() for m in (x['day']<p.split,x['day']>=p.split)])
        if k in 'AB':
            h=b['U' if k=='A' else 'V']
            z['additional']=common_index(p,x,h)
            z['alternate']=compare(p,x,h,cfg) if k=='A' else pairs(p,x,h)
            z['delta']=[[a[m].sum()/100 for m in (x['day']<p.split,x['day']>=p.split)]
                        for a in (diff,x['net']-h['net'])]
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(relative=min(t['scaled' if k=='C' else 'equal'])>0,years=t['without']>0,
                money=k=='C' or (np.min(t['delta'])>0 and min(t['additional'])>0))


def power(k,s):
    t=s['extra'][k]
    return coverage(s,'TUV') and min(t['paired'])>=20 and min(t['changes'])>=10

"""Only earlier completed sales and expired reservations of the independent T book."""
import json
import numpy as np
from k12dev import TEMP,HERE,sha
from book import SCENARIOS
from .at_open import mixed
from .orders import source,install,coverage,compare,VARIABLE,FILES as OLD
from .rules311 import pairs

FILES=(*OLD,'TRAIN330.json','rules311.py')
GROUPS=[tuple('ABCT')]
PAIRS=[(k,'T',0.) for k in 'ABC']
MATCH=False


def reference(cfg):
    name,=[k for k,v in SCENARIOS.items() if v==cfg]
    ref=json.loads((HERE/'series07'/'TRAIN330.json').read_text())
    path=TEMP/'r298a'/(name+'.npz')
    assert sha(path)==ref['r298a'][name]
    with np.load(path) as data:
        return data['T']


def history(book,cfg):
    prior=book[book['q']>0]
    order=np.lexsort((prior['j'],prior['sell']%54,prior['day']+prior['sell']//54))
    sales=prior[order]
    hours=(sales['buy']-cfg.delay-10)//6
    finished=sales['day']+sales['sell']//54
    def choose(key,d,j,h):
        if key=='B':
            a=book[(book['j']==j)&(book['day']+4<d)][-5:]
            return len(a),int((a['status']=='guard').sum())
        hour=(h-10)//6
        if key=='A':
            a=sales[(finished<d)&(abs(hours-hour)<=1)][-5:]
            return len(a),int(a['debit'].sum())
        a=sales[(finished<d)&(hours==hour)][-3:]
        return len(a),int(a['over_out'].sum())
    return choose


def prepare(p,k,r,cfg,earlier):
    d,j=r['day'],r['j']
    n,v=p.recent.get((k,d,j),(0,0))
    r['training'],r['result'],r['slot']=n,v,p.entries[k][d+p.first,j]
    r['effective']=int(k!='A' or n<5 or 200*v>=5*cfg.reserve*cfg.fraction)
    r['short']=int(k=='C' and v==3)
    p.short=bool(r['short'])


def setup(p,src,h,slots):
    result=install(p,src,dict(A=h,B=slots,C=h,T=h))
    p.adjust,p.prepare=True,prepare
    p.execute=lambda p,k,i,j,o,q,cost,cfg,limit:62 if p.short else limit
    p.extra_fields.extend([('training','i4'),('result','i8'),('slot','i2'),('effective','i1'),('short','i1')])
    return result


def rules(p):
    p.src,p.h=source(p)
    return setup(p,p.src,p.h,p.h)


def trade(p,rules,cfg,groups):
    choose=history(reference(cfg),cfg)
    p.recent={}
    slots=p.h.copy()
    for i,j in zip(*np.where(p.src.signal)):
        d=i-p.first
        for k in 'ABC':
            n,v=p.recent[k,d,j]=choose(k,d,j,p.h[i,j])
            if k=='B' and n==5 and v>=2:
                slots[i,j]+=3
    return mixed(p,setup(p,p.src,p.h,slots),cfg,groups)


def detail(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y=b[k],b['T']
        z=extra[k]=pairs(p,x,y) if k=='C' else compare(p,x,y,cfg)
        changed=(x['q']!=y['q'])|((x['q']>0)&((x['buy']!=y['buy'])|(x['sell']!=y['sell'])))
        diff=x['net']-y['net']
        dates=p.days[x['day']]
        months=np.array((dates.year-2015)*12+dates.month-1)
        vals=np.zeros(84,np.int64)
        np.add.at(vals,months,diff)
        peak=np.array([vals[:48].argmax(),48+vals[48:].argmax()])
        z.update(annual=vals.reshape(7,12).sum(1)/100,peak_month=peak,peak_net=vals[peak]/100,
                 without=([vals[:48].sum(),vals[48:].sum()]-vals[peak])/100,
                 changes=[(m&changed).sum() for m in (x['day']<p.split,x['day']>=p.split)])
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(relative=min(t['scaled' if k=='A' else 'equal'])>0,month=min(t['without'])>0)


def power(k,s):
    t=s['extra'][k]
    return coverage(s,'T') and min(t['paired'])>=20 and min(t['changes'])>=10

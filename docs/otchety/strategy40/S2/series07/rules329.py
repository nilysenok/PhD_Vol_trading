"""Only earlier reservations and actual positions may veto an evening decision."""
import json
import numpy as np
from k12dev import TEMP,HERE,sha
from book import SCENARIOS
from .at_open import mixed
from .late import strongest,fall,create,VARIABLE,MATCH,coverage
from .filters import detail_common,misses,PAIRS,FILES as OLD
from .rules318 import origin

FILES=(*OLD,'RESERVES329.json','filters.py')
GROUPS=[tuple('ABCUY')]
EXTERNAL=dict(A='A',B='U',C='X',Y='X',U='X')


def sources(cfg):
    name,=[k for k,v in SCENARIOS.items() if v==cfg]
    ref=json.loads((HERE/'series07'/'RESERVES329.json').read_text())
    out={}
    for k,item in ref.items():
        path=TEMP/item['run']/(name+'.npz')
        assert sha(path)==item['scenarios'][name]
        with np.load(path) as data:
            out[k]=data[k]
    return out


def ownership(rows,key,delay):
    veto={}
    for r in rows:
        day,j=int(r['day']),int(r['j'])
        start=54*day+int(r['buy'])
        if key=='C':
            start-=delay
        elif not r['q']:
            continue
        for d in range(day,day+5):
            boundary=54*d+51
            if start>=boundary:
                continue
            if key in 'AY' and 54*day+int(r['sell'])<boundary:
                continue
            assert (d,j) not in veto
            veto[d,j]=day
    return veto


def prepare(p,k,row,cfg,earlier):
    pair=row['day'],row['j']
    owner=p.owners[k].get(pair,-1)
    row['source_day']=owner
    row['effective']=int(owner<0)


def assign(p,m):
    r=create(p,dict.fromkeys('ABCUY',m),51)
    p.adjust,p.prepare=True,prepare
    p.extra_fields.extend([('source_day','i4'),('effective','i1')])
    return r


def rules(p):
    return assign(p,strongest(p.close[:,:,45])&fall(p,49,51))


def trade(p,rules,cfg,groups):
    p.outer=sources(cfg)
    p.owners={k:ownership(p.outer[EXTERNAL[k]],k,cfg.delay) for k in 'ABCY'}
    p.owners['U']={}
    return mixed(p,rules,cfg,groups)


def common_dates(x,y):
    def days(z):
        return {(r['j'],d) for r in z if r['q'] for d in
                range(int(r['day']),int(r['day'])+int(r['sell'])//54+1)}
    return len(days(x)&days(y))


def detail(p,b,arr,cfg):
    extra=detail_common(p,b,PAIRS+[('Y','U',0.)])
    for key,x in b.items():
        control=p.outer[EXTERNAL[key]]
        extra[key].update(**origin(p,x,control),common_dates=common_dates(x,control),
                          veto=(x['effective']==0).sum())
        if key!='U':
            extra[key].update(misses(p,x,b['U']))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(relative=min(t['comparison'])>0,clean=max(t['gone'])<0)


def power(k,s):
    v=s['extra'][k]
    return coverage(s,'U') and min(v['paired'])>=20 and min(v['skip'])>=10

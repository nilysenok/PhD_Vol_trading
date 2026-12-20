"""Measure selection on separately funded calendars at the same fixed horizon."""
import numpy as np
from series07.rules333 import changes
from .corridor import VARIABLE,regular,choose,install,preparation,coverage

KEYS='ABCTW'
GROUPS=[(k,) for k in KEYS]
PAIRS=[(k,'T',0.) for k in 'ABC']
MATCH=False
FILES=('select.py','verify_select.py','../series07/rules333.py','../series06/rules292.py',
       '../series06/rules258.py','../series06/rules260.py','../series07/late.py')


def early(p,k,i,j,buy,hit,cfg):
    return buy+6-cfg.delay


def rules_for(p,selectors):
    h=choose(p,selectors)
    h['W']=regular(p)
    out=install(p,h,early)
    p.extra_fields.append(('initial','i2'))
    def prepare(p,k,a,cfg,earlier):
        preparation(p,k,a,cfg,earlier)
        a['initial']=0 if k=='W' else h['T'][p.first+a['day'],a['j']]
    p.prepare=prepare
    return out


def split(p,x,y):
    daily={(r['day'],r['j']):r for r in y if r['q']}
    credit=np.zeros((2,6,2),np.int64)
    for r in x[x['q']>0]:
        d,j,w=r['day'],r['j'],int(r['net'])
        z=credit[int(d>=p.split)]
        s=daily.pop((d,j),None)
        if s is None:
            z[0]+=[1,w]
        elif s['buy']!=r['buy']:
            z[1]+=[1,w-s['net']]
        else:
            assert r['o']==s['o'] and r['sell']==s['sell'] and r['x']==s['x']
            z[2]+=[1,w-s['net']]
        hit=0<=r['hit']<r['sell']
        z[4+int(hit)]+=[1,w]
    for s in daily.values():
        credit[int(s['day']>=p.split),3]+=[1,s['net']]
    assert credit[:,:3,1].sum()-credit[:,3,1].sum()==x['net'].sum()-y['net'].sum()
    return credit/[1,100]


def detail(p,b,arr,cfg):
    z={}
    for k in 'ABCT':
        t=z[k]=dict(composition=split(p,b[k],b['T']))
        if k=='T':
            continue
        for ref in 'TW':
            v=t[ref]=changes(p,b[k],b[ref],cfg)
            v['cash']=[m.sum()/100 for m in np.split(arr[k]['net']-arr[ref]['net'],[p.split])]
        t['comparison']=t['T']['scaled']
    return z


def power(k,s):
    t=s['extra'][k]
    z=t['composition']
    return coverage(s,'TW') and min(z[:,2,0])>=20 and min(z[:,3,0])>=10


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(relative=min(t['comparison'])>0,
                regular=min(*t['W']['scaled'],*t['W']['cash'])>0)

"""Interrupt ownership after a reversal. Observe subsequent bars before any new buy."""
from dataclasses import replace
import numpy as np
from series05.rules218 import morning,FILES as OLD
from series04.rules180 import scale,normalized
from book import charge,price

FILES=(*OLD,'../series05/rules218.py','../series04/rules180.py')
MATCH=False
GROUPS=[tuple('ABCDT')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def source(p):
    u=morning(p)
    g,f=p.close[:,:,0],p.close[:,:,1]
    d=u.signal&(f<g)
    p.initial=d
    return replace(u,signal=d,accept=d),p.close[:,:,45]>=g,f<g,f>=g


def schedule(first,stop,again):
    due=np.where(first,224,0)
    for i,j in zip(*np.where(first&stop)):
        due[i,j]=62
        for d in (i+2,i+3):
            if again[d,j]:
                assert due[d,j]==0
                due[d,j]=54*(i+4-d)+8
                break
    return due


def timed(n,due):
    return replace(n,signal=due>0,accept=due>0,anchor=np.where(due>0,due,224))


def rules(p):
    n,stop,down,up=source(p)
    out={'D':n}
    for k,m in zip('ABCT',(down,np.ones_like(down),up,np.zeros_like(up))):
        out[k]=timed(n,schedule(n.signal,stop,m))
    return out


def split(p,v):
    return [int(x.sum())/100 for x in np.split(v,[p.split])]


def proceeds(q,x,cfg):
    pay,fee=charge(q,price(x,-cfg.bp))
    return pay-fee


def decompose(p,x,d,cfg):
    initial=p.initial[x['day']+p.first,x['j']]
    first=x[initial]
    assert len(first)==len(d)
    for f in ('day','j','buy','o','q','debit'):
        assert np.array_equal(first[f],d[f])
    saved=missing=resize=failed=0
    repeats=x[~initial&(x['q']>0)]
    keys={(r['day'],r['j']):r for r in repeats}
    for y,z in zip(first,d):
        i,j=int(y['day']),int(y['j'])
        key=next(((i+h,j) for h in (2,3) if (i+h,j) in keys),None)
        if key is None:
            missing+=int(y['net']-z['net'])
            continue
        v=keys.pop(key)
        if not y['q']:
            failed+=int(v['net'])
            continue
        assert y['sell']//54==1 and y['sell']<54*(key[0]-i)
        assert v['sell']+54*(key[0]-i)==z['sell'] and v['x']==z['x']
        q=min(int(v['q']),int(y['q']))
        gap=proceeds(q,y['x'],cfg)-sum(charge(q,price(v['o'],cfg.bp)))
        saved+=gap
        resize+=int(v['net']+y['net']-z['net'])-gap
    assert not keys and saved+resize+missing+failed==x['net'].sum()-d['net'].sum()
    return dict(again=[(repeats['day']<p.split).sum(),(repeats['day']>=p.split).sum()],
                repeat_net=repeats['net'].sum()/100,quote=saved/100,amount=resize/100,
                missed=missing/100,failed=failed/100)


def detail(p,b,arr,cfg):
    extra={}
    for k,d,_ in PAIRS:
        t=extra[k]=decompose(p,b[k],b[d],cfg)
        t['comparison']=normalized(scale(p,b[k]),scale(p,b[d]))
        t['vs_short']=split(p,arr[k]['net']-arr['T']['net'])
    extra['A']['opposite']=min(v for k in 'BC' for v in split(p,arr['A']['net']-arr[k]['net']))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,opposite=k!='A' or t['opposite']>0)


def power(k,s):
    t=s['extra'][k]
    return min(t['again'])>=10 and min(t['paired'])>=20

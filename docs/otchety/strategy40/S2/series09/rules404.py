"""Known elapsed calendar time with a separate current-day reference."""
import numpy as np
from .corridor import coverage,departure,window
from .select import VARIABLE,MATCH,changes,split
from .rules403 import FILES as OLD,windows,schedule,chain,describe
FILES=(*OLD,'rules403.py')
GROUPS=[(k,) for k in 'ABCTWU']
PAIRS=[('A','T',0.),('B','T',0.),('C','U',0.)]


def dates(p):
    days=np.asarray(p.calendar,dtype='datetime64[D]')
    step=np.r_[0,np.diff(days).astype(int)]
    monday=p.calendar.dayofweek.to_numpy()==0
    return step==1,(step==3)&monday,step>3


def calendar(p):
    t=np.zeros(p.present.shape[:2],int)
    for h,ok in windows(p):
        t[(t==0)&ok]=h
    u=10*departure(p,10,window(p,10))
    a,b,c=dates(p)
    return dict(A=t*a[:,None],B=t*b[:,None],C=u*c[:,None],T=t,U=u)


def rules(p):
    return schedule(p,calendar(p),'CU')


def detail(p,b,arr,cfg):
    extra=describe(p,b,arr,cfg)
    extra['U']=dict(composition=split(p,b['U'],b['T']))
    for k in 'ABCTU':
        t=extra[k]
        t['chain']=chain(p,b[k])
        if k not in 'ABC':
            continue
        x=t['U']=changes(p,b[k],b['U'],cfg)
        x['cash']=[m.sum()/100 for m in np.split(arr[k]['net']-arr['U']['net'],[p.split])]
        if k=='C':
            t['comparison']=x['scaled']
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return {r:min(*t[r]['cash'],*t[r]['scaled'])>0 for r in 'TUW'}


def power(k,s):
    v=s['extra'][k]['U' if k=='C' else 'T']['flow']
    return coverage(s,'TUW') and min(v[:,1])>=20 and min(v[:,2])>=10

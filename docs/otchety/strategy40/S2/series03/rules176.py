"""One turnover cap for two separately priced evening instructions."""
from dataclasses import replace
import numpy as np
from k12dev import cap
from book import execute
from series02.daily import lag
from series02.legs import fund
from .rules161 import recovery,PAIRS,GROUPS,FILES as HISTORY
from .night import info,scaled
FILES=(*HISTORY,'rules161.py','../series02/legs.py')


def rules(p):
    u=recovery(p)
    p.hold=u.signal
    return dict.fromkeys('ABCD',replace(u,budget='legs'))


def trade(p,r,cfg):
    v=cap(p,46+cfg.delay,cfg.upper)
    u=replace(r['D'],budget='past')
    a=replace(u,accept=u.signal&(v*cfg.participation>=cfg.reserve))
    c=replace(u,weight=np.nan_to_num((lag(v)/v).clip(0,1)))
    def assemble(money):
        b=[execute(p,replace(u,entry=t,weight=.5,budget='common_two'),cfg,money-2,True) for t in (46,47)]
        return dict(B=b,**{k:[execute(p,row,cfg,money,True)] for k,row in zip('ACD',[a,c,u])})
    return fund(p,cfg,assemble)


def detail2(p,b,arr,cfg):
    from book import price,charge
    first,second=p.legs['B']
    spent=np.zeros(len(first),int)
    for t in (first,second):
        for i in np.flatnonzero(t['q']):
            v=t[i]
            spent[i]+=sum(charge(int(v['q']),price(v['o'],cfg.bp)))
    assert np.all(spent<=cfg.reserve)
    return {k:dict(**info(p,b[k]),equal=scaled(b[k],b['D'],p.split),
                   second_order=second['net'].sum()/100,orders=[(v['q']>0).sum() for v in (first,second)])
            for k in 'ABC'}


def checks(k,s):
    t={}
    last=0
    for name in ('base','m50','m100'):
        h=s[name]
        a,d=h['arms'][k],h['arms']['D']
        t['equal_'+name]=min(h['extra'][k]['equal'])>0
        t['pressure_'+name]=a['over_buy']<=d['over_buy'] and a['over_sell']<=d['over_sell']
        t['cash_'+name]=a['net']>last and min(a['halves'])>0 and min(h['tests'][k]['halves'])>0
        last=a['net']
    return t

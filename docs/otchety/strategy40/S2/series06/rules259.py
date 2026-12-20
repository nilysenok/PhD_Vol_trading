"""One purchase per initial decline, no short holding can precede a delayed buy."""
import numpy as np
from book import charge,price
from .rules258 import source,timed,split,scale,normalized,MATCH,GROUPS,FILES as PRIOR

FILES=(*PRIOR,'rules258.py','at_open.py')
PAIRS=[('A','B',0.),('B','T',0.),('C','D',0.)]
VARIABLE=True


def planned(first,evening,hour,low,down):
    due={k:np.zeros_like(first,int) for k in 'ABCDT'}
    for i,j in zip(*np.where(first)):
        due['D'][i,j]=224
        due['T'][i+2,j]=116
        if evening[i,j]:
            due['B'][i+2,j]=116
        if low[i,j]:
            due['C'][i,j]=224
        for r in (i+2,i+3):
            if down[r,j]:
                for k,v in (('A',evening),('C',hour)):
                    if v[i,j]:
                        due[k][r,j]=54*(i+4-r)+8
                break
    return due


def rules(p):
    n,stop,down,_=source(p)
    g,h=p.close[:,:,0],p.close[:,:,7]
    due=planned(n.signal,stop,h>=g,h<g,down)
    p.entries={k:np.where((k=='C')&(v==224),8,2) for k,v in due.items()}
    return {k:timed(n,v) for k,v in due.items()}


def detail(p,b,arr,cfg):
    extra={}
    for k,h,_ in PAIRS:
        x=b[k]
        retained={(int(r['day']),int(r['j'])):r for r in b['D'] if r['q']}
        n=np.zeros(2,int)
        count=n.copy()
        quote=residual=unmatched=0
        for r in x[x['q']>0]:
            start=int(r['day'])+int(r['sell'])//54-4
            j=int(r['j'])
            assert p.initial[start+p.first,j]
            idx=int(start>=p.split)
            count[idx]+=1
            prev=retained.pop((start,j),None)
            if prev is None:
                unmatched+=int(r['net'])
                continue
            assert prev['x']==r['x'] and prev['sell']%54==r['sell']%54
            n[idx]+=1
            q=int(min(prev['q'],r['q']))
            cash=sum(charge(q,price(prev['o'],cfg.bp)))-sum(charge(q,price(r['o'],cfg.bp)))
            quote+=cash
            residual+=int(r['net']-prev['net'])-cash
        unmatched-=sum(int(t['net']) for t in retained.values())
        assert quote+residual+unmatched==x['net'].sum()-b['D']['net'].sum()
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,b[h])),matched=n,booked=count,
                      later=((x['q']>0)&(x['sell']//54<4)).sum(),quote=quote/100,amount=residual/100,
                      skipped=unmatched/100,vs_full=split(p,arr[k]['net']-arr['D']['net']))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,full=min(t['vs_full'])>0)


def power(k,s):
    t=s['extra'][k]
    return min(t['booked'])>=10 and min(t['matched'])>=20

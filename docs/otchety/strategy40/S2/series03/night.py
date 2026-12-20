"""One signal per non-overlapping pair. Decompose at the last and first observations."""
import numpy as np
from k12dev import past
from book import Rule
from performance import holm
from rules76 import detail
from series02.daily import lag


def events(p,slot=45):
    e=p.close[:,:,slot]
    x=np.log(e/lag(e))
    m=p.market[:,slot,3,None]
    r=x-np.log(m/lag(m))
    y=np.log(e/p.open[:,:,1])
    out=[]
    for z in [x,r,y]:
        med,s=past(z,60,120),past(z,60,120,True)
        test=(z<0)&(s>0)&(z<med-2*s)
        if z is r:
            test&=x<0
        out.append((z,s,test))
    return out


def starts(p,condition):
    out=np.zeros_like(condition)
    for i in range(p.first,len(out)-1):
        out[i]=condition[i]&~out[i-1]
    return out


def order(p,z,s,e,slot=45):
    value=p.close[:,:,slot]
    return Rule(value,z,s,e,e,np.full_like(z,np.inf),value,slot+1,49,'hold')


def info(p,b):
    v=detail(p,dict(A=b,B=b[:0]))['A']
    c=b[b['sell']>=54]
    gross=c['debit'].sum()
    blocked=np.zeros(len(p.days))
    np.add.at(blocked,c['day'],c['debit']/100)
    v.update(first=(c['net']-c['next_net']).sum()/100,second=c['next_net'].sum()/100,
             after=c['next_net'].sum()/100-v['overnight'],peak=blocked.max(),
             average=gross/100/len(p.days),interest=np.sum(blocked[:-1]*p.rf[1:]))
    return v


def decision(result,module):
    scores=result['scenarios']
    base=scores['base']
    tests=base['tests']
    raw=[]
    for k,right,_ in result['pairs']:
        t=tests[k]
        entry=base['extra'][k]
        powered=t['powered'] and (not entry['count'] or min(entry['halves'])>=20)
        if hasattr(module,'power'):
            powered &= module.power(k,base)
        t['powered']=t['checks']['coverage']=bool(powered)
        t['checks']['joint']=bool(scores['joint']['arms'][k]['net']>0)
        if hasattr(module,'checks'):
            t['checks'].update(module.checks(k,scores))
        raw.append(t['blocks']['21']['p'] if t['powered'] else 1.)
    for k,v in zip('ABC',holm(raw)):
        t=tests[k]
        t['adjusted']=v
        t['checks']['holm']=v<.05
        t['effect']=all(t['checks'].values())
    status='REJECT' if all(t['powered'] for t in tests.values()) else 'INSUFFICIENT'
    result['decision']='ADVANCE' if any(t['effect'] for t in tests.values()) else status


def scaled(x,y,split):
    result=[]
    for early in [True,False]:
        a,b=[v[(v['day']<split)==early] for v in (x,y)]
        sx,sy=[r['debit'].sum() for r in (a,b)]
        result.append((a['net'].sum()/max(1,sx)-b['net'].sum()/max(1,sy))*min(sx,sy)/100)
    return result


def filtered(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        rows=b[k]
        yes=rows['q']>0
        assert np.array_equal(rows[yes],b['D'][yes])
        extra[k]=dict(**info(p,rows),equal=scaled(rows,b['D'],p.split))
    return extra


def normal(k,s):
    return dict(equal=min(s['base']['extra'][k]['equal'])>0)


def books(p,z,s,e,masks):
    from dataclasses import replace
    r=replace(order(p,z,s,e),exit='morning',anchor=np.zeros_like(z))
    return {k:replace(r,accept=e&a) for k,a in zip('ABCD',list(masks)+[e])}


def layers(p,b,arr,cfg):
    extra=filtered(p,b,arr,cfg)
    ref=b['D']
    cell=p.layer[ref['day']+p.first,ref['j']]
    for k in 'ABC':
        result=np.zeros(2)
        sizes=[]
        for value in np.unique(cell):
            mask=cell==value
            x,y=b[k][mask],ref[mask]
            result+=scaled(x,y,p.split)
            for part in (x['day']<p.split,x['day']>=p.split):
                if (y['q'][part]>0).any():
                    sizes.append((x['q'][part]>0).sum())
        extra[k].update(bands=sizes,adjust=result)
    return extra


def strength(k,s):
    return min(s['extra'][k]['bands'],default=0)>=10


def band_check(k,s):
    return dict(**normal(k,s),size=min(s['base']['extra'][k]['adjust'])>0)


def different(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y=arr[k],arr['D']
        both=(x['q']>0)&(y['q']>0)
        values=[]
        for j in (k,'D'):
            h=b[j]
            mask=both[h['day'],h['j']]
            values.append(h['net'][~mask].sum()/100)
        extra[k]=dict(**info(p,b[k]),equal=scaled(b[k],b['D'],p.split),
                      common=both.sum(),outside=values)
    return extra

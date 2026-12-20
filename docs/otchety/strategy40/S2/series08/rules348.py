"""Fresh capital at the fourth morning. Preserve refused appointments."""
from dataclasses import replace
import numpy as np
from book import Rule,price,charge
from series07.orders import VARIABLE,submit,source,coverage
from series07.rules332 import block,later,evening,pairs
from series04.rules180 import scale,normalized
from .rules347 import regular
from .horizon import FILES as OLD

FILES=(*OLD,'rules347.py','../series07/late.py','../series07/verify_late.py')
PAIRS=[(k,'W',0.) for k in 'ABC']
GROUPS=[tuple(g) for g in ('A','B','C','W','TU','X')]
MATCH=False


def setup(p,src,h,n,slots,filtered):
    p.extra_fields=[('posted','i8'),('guard','f8'),('trigger_day','i4'),
                    ('release','i4'),('nday','i4'),('reason','U14')]
    p.market_only,p.submit,p.entries,p.trigger=True,submit,{},{}
    active=block(p,src.signal,8)
    blank=np.full_like(src.shock,np.nan)
    days=np.arange(len(active))[:,None]-p.first
    selected=[np.where(active,a,np.nan) for a in (src.reference,src.shock,src.scale)]
    original=replace(src,signal=active,reference=selected[0],shock=selected[1],scale=selected[2])
    shifted=np.roll(active,4,0)
    regular_days=block(p,regular(p),4)
    seen=np.full(active.shape,-1,int)
    for i,j in zip(*np.where(active)):
        event=later(n,i,j)
        if event>=0:
            seen[i,j]=event-p.first
    out={}
    reasons={}
    for k in 'TUX'+''.join(slots):
        after=k in slots and k!='W'
        if k in 'TUX':
            rule=src if k=='X' else original
            e=rule.signal
        else:
            e=regular_days if k=='W' else shifted
            ref=[np.roll(v,4,0) for v in selected] if after else [blank]*3
            rule=Rule(*ref,e,e,src.target,src.anchor,2,52,'multi')
        slot=slots.get(k,h)
        p.entries[k]=np.where(e,slot,2)
        p.trigger[k]=np.where(e,days-(4 if after else 0),-1)
        reason=np.full(e.shape,'order',dtype='U14')
        if after:
            reason[np.roll(seen,4,0)>=0]='N'
            if filtered and k in 'BC':
                f=p.close[:,:,1]
                against=rule.reference if k=='B' else np.roll(p.close[:,:,45],1,0)
                reason[(reason=='order')&~np.isfinite(f+against)]='no_price'
                reason[(reason=='order')&(f>=against)]='no_confirm'
        available=np.isfinite(np.take_along_axis(p.close,(p.entries[k]-1)[:,:,None],2)[:,:,0])
        reason[(reason=='order')&~available]='no_guard'
        reasons[k]=reason
        out[k]=replace(rule,accept=e&(reason=='order'),anchor=np.full_like(blank,440 if k=='U' else 224))
    def prepare(p,k,r,cfg,earlier):
        d,j=r['day'],r['j']
        t=r['trigger_day']=p.trigger[k][p.first+d,j]
        r['nday']=seen[p.first+t,j] if k not in 'WX' else -1
        r['release']=t+(4 if k in 'WX' else 8)
        r['reason']=reasons[k][p.first+d,j]
    p.prepare=prepare
    return out


def rules(p):
    return setup(p,*source(p),block(p,evening(p)[2],5),dict.fromkeys('ABCW',8),True)


def net(r,q,cfg):
    credit,fee=charge(q,price(r['x'],-cfg.bp))
    return credit-fee-sum(charge(q,price(r['o'],cfg.bp)))


def bridge(p,late,u,t,cfg):
    assert np.array_equal(late['trigger_day'],u['day']) and np.array_equal(late['j'],u['j'])
    columns='common equal_net hold extra quote size missed new clean_n clean_gain no_n'.split()
    a=np.zeros((len(late),len(columns)),np.int64)
    for i,(l,r,s) in enumerate(zip(late,u,t)):
        if r['nday']==-1:
            a[i,-1]=r['net']-s['net']
        if l['q'] and r['q']:
            assert r['nday']==-1 and l['sell']+216==r['sell'] and l['x']==r['x']
            q=int(min(l['q'],r['q']))
            l0,u0,t0=[net(v,q,cfg) for v in (l,r,s)]
            clean=not any(v['over_in'] or v['over_out'] for v in (l,r,s))
            a[i,:6]=[1,l0,u0-t0,l0-u0+t0,l0-u0,l['net']-r['net']-l0+u0]
            a[i,8:10]=[int(clean),l0 if clean else 0]
        else:
            a[i,6:8]=[r['net'],l['net']]
    assert np.array_equal(a[:,4]+a[:,5]-a[:,6]+a[:,7],late['net']-u['net'])
    halves=np.stack([m.sum(0) for m in np.split(a,[np.searchsorted(u['day'],p.split)])])
    result={k:v if k in ('common','clean_n') else v/100 for k,v in zip(columns,halves.T)}
    y=p.days.year.to_numpy()
    start=late['trigger_day']
    for name,cross in [('year',y[start]!=y[late['day']]),('half',(start<p.split)&(late['day']>=p.split))]:
        result[name]=[cross.sum(),(cross&(late['q']>0)).sum(),late['net'][cross].sum()/100]
    return result


def detail(p,b,arr,cfg):
    extra={'U':pairs(p,b['U'],b['T'])}
    for k in 'ABC':
        extra[k]=dict(comparison=normalized(scale(p,b[k]),scale(p,b['W'])),
                      bridge=bridge(p,b[k],b['U'],b['T'],cfg))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(regular=min(t['comparison'])>0,shared=min(t['bridge']['equal_net'])>0)


def power(k,s):
    return coverage(s,'WTUX') and min(s['extra'][k]['bridge']['common'])>=20

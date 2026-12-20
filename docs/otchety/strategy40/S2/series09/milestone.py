"""One real position, different events starting only at its actual purchase."""
import numpy as np
from .corridor import VARIABLE,coverage,choose,departure,install,preparation,split,path

FILES=('milestone.py','verify_milestone.py','test_milestone.py')
GROUPS=[tuple('ABCTF')]
PAIRS=[(k,'T',0.) for k in 'ABC']


def setup(p,trigger,keys='ABCTF',fallback=None):
    h=choose(p,dict(T=departure))['T']
    out=install(p,dict.fromkeys(keys,h),None)
    p.extra_fields.append(('trigger','i2'))
    def prepare(p,k,a,cfg,earlier):
        preparation(p,k,a,cfg,earlier)
        a['trigger']=-1
    def early(p,k,i,j,o,q,cfg):
        r=p.current
        b=int(r['buy'])
        t=trigger(p,k,i,j,b,o,q,cfg,r)
        assert t==-1 or b<=t<=50
        r['trigger']=t
        if fallback:
            when=fallback(p,k,i,j,b,t,cfg)
        else:
            when=51 if k=='F' else t+1
        # Diagnostic only, including crossings that take place after a sale.
        hit=p.close[i,j,b:51]>=r['center']
        if hit.any():
            r['hit']=b+int(hit.argmax())
        if when:
            assert b<when+cfg.delay<=52
            p.quick=when
            return True
        return False
    p.early,p.prepare=early,prepare
    return out


def same(p,x,y):
    mask=x['q']>0
    a,b=x[mask],y[mask]
    i,j=p.first+a['day'],a['j']
    opening=p.market[i,a['buy'],0]
    def sale(t):
        return p.market[i+t['sell']//54,j,t['sell']%54,0]
    diff=a['net']-b['net']-a['debit']*(sale(a)-sale(b))/opening
    use=np.isfinite(diff)
    result=split(p,x,y)
    parts=[m&use for m in (a['day']<p.split,a['day']>=p.split)]
    result.update(paired=[m.sum() for m in parts],equal=[diff[m].sum()/100 for m in parts])
    return result


def detail(p,b,arr,cfg):
    extra={}
    for k in 'ABCT':
        x=b[k].copy()
        x['hit']=x['trigger']
        v=extra[k]=dict(path=path(p,x,cfg))
        if k in 'ABC':
            v.update(split(p,b[k],b['T']))
            v['fixed']=same(p,b[k],b['F'])
            v['cash']=[m.sum()/100 for m in np.split(arr[k]['net']-arr['F']['net'],[p.split])]
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(fixed=min(*t['cash'],*t['fixed']['equal'])>0)


def power(k,s):
    t=s['extra'][k]
    return coverage(s,'TF') and min(t['changes'])>=10 and min(t['fixed']['paired'])>=20

"""One-sided observation of M and X. Range re-entry can be individual or synchronous."""
import numpy as np
from series07.orders import source
from series07.at_open import mixed
from .join import VARIABLE,MATCH,coverage,create,describe,block,overlap
from .streams import build,FILES

KEYS='ABCTUVWMX'
GROUPS=[(k,) for k in KEYS]
PAIRS=list(zip('ABC','TUV',[0.]*3))
REFS=dict(A='TW',B='UWA',C='VWAT')


def return_to(p,i,j,h,k):
    values=p.close[i,j,h-9:h-3]
    path=p.close[i,j,k:51]
    hit=np.flatnonzero((path>=values.min())&(path<=values.max()))
    return k+int(hit[0]) if hit.size else -1


def schedule(p,key,i,j,o,q,cfg):
    if key in 'MXU':
        return False
    h=int(p.entries[key][i,j])
    k=h+cfg.delay
    p.quick=51
    if key in 'ABC':
        own=return_to(p,i,j,h,k)
        peers=np.flatnonzero(p.entries['T'][i]==h)
        orders=[return_to(p,i,m,h,k) for m in peers] if key=='A' else [own]
        first=min((t for t in orders if t>=0),default=-1)
        p.row['own'],p.row['trigger']=own,first
        if first>=0:
            p.quick=first+1
        elif key=='B':
            return False
    return True


def rules(p):
    src,_=build(p)
    src[4]=source(p)
    m,x=src[1][0],src[4][0]
    h=5*block(p,src[5][1]>0,1)
    ix=dict(dict.fromkeys('ABCTUV',h),W=7*block(p,src[7][1]>0,1),M=m.signal.astype(int),X=4*x.signal)
    due=dict(dict.fromkeys('ABCTUVW',np.full(h.shape,62)),M=m.anchor,X=x.anchor)
    out=create(p,src,ix,due,1)
    for k in 'MX':
        p.release[k]=np.where(ix[k],p.release[k]+3,-1)
    prep=p.prepare
    p.extra_fields.extend([('effective','i1'),('own','i2'),('trigger','i2'),('held','i1')])
    def before(p,k,a,cfg,earlier):
        prep(p,k,a,cfg,earlier)
        p.row=a
        a['own']=a['trigger']=-1
        a['effective']=1
        if k not in 'CV':
            return
        d,j,t=int(a['day']),int(a['j']),int(a['known_at'])
        a['held']=sum(flag for start,end,flag in p.claims[j] if start<t<=end)
        a['effective']=int(a['held']==0)
    p.adjust,p.prepare,p.early=True,before,schedule
    return out


def trade(p,rules,cfg,groups):
    b=mixed(p,{k:rules[k] for k in 'MX'},cfg,groups[-2:])
    p.claims={j:[] for j in range(17)}
    for k,flag in zip('MX',[1,2]):
        for a in b[k][b[k]['q']>0]:
            start=54*int(a['day'])
            p.claims[a['j']].append((start+int(a['buy']),start+int(a['sell']),flag))
    b.update(mixed(p,{k:rules[k] for k in 'ABCTUVW'},cfg,groups[:-2]))
    return b


def detail(p,b,arr,cfg):
    extra=describe(p,b,arr,cfg,PAIRS,REFS)
    for k,d,_ in PAIRS:
        x,y=b[k],b[d]
        shift=(x['q']>0)&(y['q']>0)&(x['sell']!=y['sell'])
        peer=shift&(x['trigger']>=0)&((x['trigger']<x['own'])|(x['own']==-1))
        excluded=(x['held']!=0)&(b['T']['q']>0)
        z=np.zeros((2,3,2),np.int64)
        for pos,m in enumerate((x['day']<p.split,x['day']>=p.split)):
            for idx,mask in enumerate((peer,(x['own']>=0)&~peer,(x['own']<0)&~peer)):
                hit=m&mask&(x['q']>0)
                z[pos,idx]=[hit.sum(),x['net'][hit].sum()]
        independent=overlap(p,x,np.concatenate([b['M'],b['X']]))
        extra[k].update(counts=[[int((m&f).sum()) for f in (shift,peer,excluded)]
                                for m in (x['day']<p.split,x['day']>=p.split)],
                        classes=z/[1,100],apart=independent[:,4])
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    def cuts(name):
        z=s[name]['extra'][k]
        return min(*z['cut'],*z['delta_cut'])>0
    return dict(other=min(*t['comparison'],*t['W']['cash'],*t['W']['scaled'])>0,
                earlier=k=='A' or min(t['A']['cash'])>0,apart=k!='C' or min(t['apart'])>0,
                robust=all(cuts(h) for h in ('base','b7','late','joint','b12')))


def power(k,s):
    t=s['extra'][k]
    col=dict(A=1,B=0,C=2)[k]
    return coverage(s,KEYS) and min(t['paired'])>=20 and min(min(r[0],r[col]) for r in t['counts'])>=10

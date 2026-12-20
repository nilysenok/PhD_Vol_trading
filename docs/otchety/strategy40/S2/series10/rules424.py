"""Conditional composition at fixed mean, under one common reservation."""
import math
import numpy as np
from book import Scenario
from series07.orders import install,source as narrow
from series07.at_open import mixed
from series07.rules333 import changes
from .rules418 import sums,removed
from .screen import opportunity
from .registry import MAIN
from .metal import obtain,fields
from .rules423 import BOOKS,GROUPS,PAIRS,prior,power

BANDS=('no_update','no_beta','no_partial','mix_loss','mix_ok','same_loss','same_ok')
SHIFT_X=True
CONTRASTS=tuple('AT BT CT LY MY NY AX BX CX AU BU CU AW BW CV'.split())
MORE=(('CT','term'),*((k+'T','split_net') for k in 'ABC'))
MATCH=False


def source(p):
    r,h=narrow(p)
    p.strong=r.signal.copy()
    p.weak=np.zeros_like(p.strong)
    p.goal=r.reference
    return r,h


def rounded(x):
    return round(float(x),10)


def composition(p,i,j,lag):
    a,z,label=fields(p,i,j,lag)
    mean=p.metal[lag][5][i].mean() if a[4] else 0.
    if not a[-1]:
        return a,mean,0.,(0.,)*10,label
    c=z[:4]
    _,f,_,_,_,_,intercept,slope,theta,_=a
    signs=tuple(float(np.sign(rounded(u))) for u in c)
    mixed_codes=min(signs)<0<max(signs)
    adverse=all(rounded(theta*(u-intercept-slope*f))<0 for u in c)
    band=BANDS[3+2*int(not mixed_codes)+int(not adverse)]
    values=(*(u-mean for u in c),*signs,float(mixed_codes),float(adverse))
    return a,mean,z[-1],values,band


def prepare(p):
    r,h=source(p)
    rules=install(p,r,{'X':h})
    b=mixed(p,rules,Scenario(),[('X',)])['X']
    out={0:[],1:[]}
    for row in b:
        i,j=p.first+int(row['day']),int(row['j'])
        k=int(h[i,j])
        x=prior(p,i,j,k,r.shock[i,j],r.scale[i,j])
        span=math.log(p.high[i,j,k-3:k].max()/p.low[i,j,k-3:k].min())
        for lag in out:
            a,m,g,z,_=composition(p,i,j,lag)
            out[lag].append(opportunity(p,row,(*x,*a[:-1],span,m,g,a[-1]),z))
    return b,out


def early(p,key,i,j,opening,q,cfg):
    if key not in 'CVN':
        return False
    lag=int(key=='N')
    if p.band[lag][i,j] not in (BANDS[3:] if key=='V' else BANDS[3:5]):
        return False
    start=int(p.entries[key][i,j])+cfg.delay+1
    for t in range(start,51):
        if p.close[i,j,t]>=p.goal_exit[lag][i,j]:
            p.quick=t+1
            return True
    return False


def choices(p,r,h):
    p.early=early
    allow={k:r.signal.copy() for k in BOOKS}
    p.band={lag:np.full(r.signal.shape,'',dtype='U12') for lag in (0,1)}
    p.goal_exit={lag:np.full(r.signal.shape,np.nan) for lag in (0,1)}
    for i,j in zip(*np.where(r.signal)):
        for lag,(a,b,c,t) in enumerate(('ABCT','LMNY')):
            x,m,g,_,reason=composition(p,i,j,lag)
            p.band[lag][i,j]=reason
            money=x[1]*x[5]
            combined=rounded(money+g)
            p.goal_exit[lag][i,j]=r.reference[i,j]*math.exp(min(combined,0.))
            no_fx=reason in ('no_beta','no_update')
            standard=no_fx or combined>rounded(r.shock[i,j])
            if not lag:
                allow['U'][i,j]=no_fx or rounded(money)>rounded(r.shock[i,j])
                allow['W'][i,j]=standard and rounded(g)>=0
                allow['V'][i,j]=standard
            allow[t][i,j]=allow[c][i,j]=standard
            allow[a][i,j]=standard and reason not in ('same_loss','same_ok')
            allow[b][i,j]=standard and reason not in ('same_loss','mix_loss')
    return install(p,r,dict.fromkeys(BOOKS,h),allow)


def rules(p):
    return choices(p,*source(p))


def detail(p,b,arr,cfg):
    extra={}
    for k,x in b.items():
        v=extra[k]=dict(daily=sums(arr[k]['net'],p.split))
        bought=x['q']>0
        parts=(x['day']<p.split,x['day']>=p.split)
        def total(values):
            return np.array([values[t].sum() for t in parts])
        i,j=x['day']+p.first,x['j']
        v.update(early=total(x['early_due']>0),missed=total(x['early_miss']),
                 leader=total(bought&p.strong[i,j]),other=total(bought&p.weak[i,j]))
        if k not in 'ABCLMN':
            continue
        lag=int(k in 'LMN')
        ref='Y' if lag else 'T'
        y=b[ref]
        band=p.band[lag][i,j]
        src=p.metal[lag][0][i]
        assigned=np.isin(band,BANDS[3:])
        assert np.array_equal(x[~assigned],y[~assigned])
        active=assigned&((y['q']>0)|bought)
        both=(y['q']>0)&bought
        assert np.array_equal(x['q'][both],y['q'][both])
        changed=active&(~both|(x['sell']!=y['sell']))
        def distinct(mask):
            return [len(np.unique(src[mask&t])) for t in parts]
        v['updates']=distinct(active)
        v['switches']=distinct(changed)
        v['bands']={}
        for name in BANDS:
            z=band==name
            v['bands'][name]=dict(n=total(z),eligible=total(z&(y['q']>0)),net=total(z*y['net'])/100,
                      own=total(z*x['net'])/100,filled=total(z&bought),changed=total(z&changed))
        mix=np.isin(band,BANDS[3:5])
        v['split_net']=total(mix*x['net'])/100
        v['split_count']=total(mix&bought)
        v['valid_count']=total(assigned&bought)
        v['own_available']=total(assigned*x['net'])/100
        if k not in 'ABC':
            continue
        v['exposure']=[]
        for section in (slice(None,p.split),slice(p.split,None)):
            left,right=[arr[key]['exp'][section].sum() for key in (k,'T')]
            nx,ny=[arr[key]['net'][section].sum()/100 for key in (k,'T')]
            v['exposure'].append(min(left,right)*(nx/left-ny/right) if min(left,right)>0 else None)
        left,right=arr[k]['net'],arr['T']['net']
        v.update(minus3=removed(left,p.split),minus3delta=removed(left-right,p.split),
                 joint_loss=sums(np.minimum((-left).clip(min=0),(-right).clip(min=0)),p.split),
                 loss=sums((-left).clip(min=0),p.split),
                 active_both=(arr[k]['active']&arr['T']['active']).sum(),screen_ok=p.screen_ok)
    for a,d in CONTRASTS:
        v=extra[a]
        t=v['vs_'+d]=changes(p,b[a],b[d],cfg)
        t['daily']=sums(arr[a]['net']-arr[d]['net'],p.split)
        if d=='T':
            v['comparison']=t['scaled']
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    delayed=s['base']['extra'][dict(A='L',B='M',C='N')[k]]
    return dict(conditional=t['screen_ok'],goals=all(s['base']['tests'][k]['goals']),
                broad=min(t['comparison'])>0,shifted=min(delayed['vs_Y']['daily'])>0,
                alternative=all(min(t['vs_'+u]['daily'])>0 for u in dict(A='XUW',B='XUW',C='XUV')[k]),
                own=min(t['own_available'])>0,split=min(t['split_net'])>0,
                term=k!='C' or min(t['vs_T']['term'])>0,
                equal_time=all(v is not None and v>0 for v in t['exposure']),
                tails=all(min(s[h]['extra'][k][col])>0 for h in MAIN
                          for col in ('minus3','minus3delta','cut','delta_cut')))

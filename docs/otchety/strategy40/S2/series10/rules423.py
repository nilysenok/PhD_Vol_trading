"""One common allocation calendar for leaders and nonleaders. Separate FX and its residual."""
import numpy as np
from book import Scenario
from series03.rules153 import regimes
from series06.rules267 import SLOTS,moves,history,choose
from series06.rules268 import pooled
from series07.orders import install,coverage
from series07.at_open import mixed
from series07.rules333 import changes
from .rules418 import sums,removed
from .screen import opportunity,GROUP
from .registry import MAIN
from .metal import obtain,fields

BOOKS='ABCTUVWXYLMN'
BANDS=('no_update','no_beta','no_partial','positive','zero','negative')
SHIFT_X=True
CONTRASTS=('AT','BT','CT','LY','MY','NY','AU','BU','CU','BW','CV','BX','TY')
MORE=(('CT','term'),)
MATCH=False
GROUPS=[tuple(BOOKS)]
PAIRS=[(k,'T',0.) for k in 'ABC']


def source(p):
    z=moves(p)
    m,s=history(z)
    _,spread=pooled(z)
    prev=moves(p,SLOTS-3)+moves(p,SLOTS-6)
    valid=np.isfinite(prev)&(s>0)&(spread>0)&(z<0)&(z<m-3*s)
    p.entries={}
    r=choose(p,'X',z,s,valid)
    usable,levels=regimes(p.close[:,:,45])
    p.strong=usable&levels[0]
    p.weak=usable&~p.strong
    p.goal=r.reference
    return r,p.entries['X']


def prior(p,i,j,h,z,s):
    t=h-3
    x=np.log(p.close[i,:,h-1]/p.open[i,:,t])
    good=np.isfinite(x)&p.present[i,:,t:h].all(1)
    good[j]=False
    peers=[a for a in GROUP.get(j,[]) if good[a]]
    movement=np.median(x[peers]) if peers else np.median(x[good]) if good.any() else 0.
    m=np.log(p.market[i,h-1,3]/p.market[i,t,0])
    return (z,s,float(h),m if np.isfinite(m) else 0.,float(not np.isfinite(m)),movement,
            float(not peers),float(p.strong[i,j]))


def prepare(p):
    r,h=source(p)
    rules=install(p,r,{'X':h})
    b=mixed(p,rules,Scenario(),[('X',)])['X']
    out={0:[],1:[]}
    for row in b:
        i,j=p.first+int(row['day']),int(row['j'])
        x=prior(p,i,j,h[i,j],r.shock[i,j],r.scale[i,j])
        for lag in out:
            a,z,_=fields(p,i,j,lag)
            out[lag].append(opportunity(p,row,(*x,*a),z))
    return b,out


def early(p,key,i,j,opening,q,cfg):
    if key not in 'CVN':
        return False
    assert p.entries[key][i,j]+cfg.delay<=44
    return (key=='V' or p.band[int(key=='N')][i,j]=='negative') and p.close[i,j,45]>=p.goal[i,j]


def choices(p,r,h):
    p.quick,p.early=50,early
    allow={k:r.signal.copy() for k in BOOKS}
    allow['U']=p.strong.copy()
    p.band={lag:np.full(r.signal.shape,'',dtype='U12') for lag in (0,1)}
    for i,j in zip(*np.where(r.signal)):
        for lag,(a,b,c,t) in enumerate(('ABCT','LMNY')):
            x,z,reason=fields(p,i,j,lag)
            p.band[lag][i,j]=reason
            money=round(float(x[1]*x[5]),10)
            valid=money>round(float(r.shock[i,j]),10) or reason in ('no_beta','no_update')
            standard=p.strong[i,j] and valid
            if not lag:
                allow['W'][i,j]=valid
                allow['V'][i,j]=standard
            allow[t][i,j]=allow[c][i,j]=standard
            allow[a][i,j]=standard and reason!='negative'
            allow[b][i,j]=standard or (p.weak[i,j] and valid and reason=='positive'
                                         and round(float(z[4]),10)>0)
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
                alternative=all(min(t['vs_'+u]['daily'])>0 for u in dict(A='U',B='UWX',C='UV')[k]),
                own=min(t['own_available'])>0,term=k!='C' or min(t['vs_T']['term'])>0,
                equal_time=all(v is not None and v>0 for v in t['exposure']),
                tails=all(min(s[h]['extra'][k][col])>0 for h in MAIN
                          for col in ('minus3','minus3delta','cut','delta_cut')))


def power(k,s):
    t=s['extra'][k]
    return (coverage(s,k+'T') and min(t['paired'])>=20 and
            min(t['updates'])>=20 and min(t['switches'])>=10)

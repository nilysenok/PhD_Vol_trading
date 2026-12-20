"""Observe yesterday's simultaneous markdown. Only a new statement permits a change."""
from dataclasses import replace
import numpy as np
from book import Scenario
from series03.night import events
from series04.longbook import order,block
from series07.orders import install,coverage,compare
from series07.rules333 import changes
from series07.at_open import mixed
from .fx import features,obtain
from .screen import GROUP,opportunity
from .registry import MAIN
from .rules418 import removed,sums

BOOKS='ABCTUVLMN'
BANDS=('no_update','no_beta','positive','zero','negative')
SHIFT_X=False
CONTRASTS=('AT','BT','CT','LT','MT','NT','BU','CV')
MORE=(('BT','quote'),('CT','term'))
MATCH=False
GROUPS=[tuple(BOOKS)]
PAIRS=[(k,'T',0.) for k in 'ABC']


def source(p):
    z,s,u=events(p)[1]
    pos=block(p,u,5)
    def move(y):
        return np.where(np.roll(pos,1,axis=0),np.roll(y,1,axis=0),np.nan)
    src=order(p,move(z),move(s),np.roll(pos,1,axis=0),224,2)
    return replace(src,reference=move(p.close[:,:,45]))


def state(p,src,lag):
    result=np.full(src.signal.shape,'',dtype='U10')
    for i,j in zip(*np.where(src.signal)):
        if not p.fx[lag][0][i]:
            label='no_update'
        elif not np.isfinite(p.fx[lag][3][i,j]):
            label='no_beta'
        else:
            g=round(float(features(p,i,j,lag)[3]),10)
            label='positive' if g>0 else 'negative' if g<0 else 'zero'
        result[i,j]=label
    return result


def setup(p,src):
    p.band={lag:state(p,src,lag) for lag in (0,1)}
    slots=dict.fromkeys(BOOKS,2)
    slots['U']=8
    filters={}
    for lag,k in enumerate(('AB','LM')):
        reject=np.isin(p.band[lag],('negative','zero'))
        filters[k[0]]=~reject
        wait=p.band[lag]=='negative'
        slots[k[1]]=np.where(wait,8,2)
        filters[k[1]]=~wait|(p.close[:,:,7]<p.close[:,:,1])
    p.execute=execute
    return install(p,src,slots,filters)


def execute(p,key,i,j,opening,q,paid,cfg,limit):
    early=key=='V' or (key in 'CN' and p.band[int(key=='N')][i,j] in ('negative','zero'))
    return 62 if early else limit


def rules(p):
    return setup(p,source(p))


def known(p,i,j,src):
    y=p.close[i-1,:,45]
    x=np.log(y/p.close[i-2,:,45])
    others=[x[k] for k in range(len(x)) if k!=j and np.isfinite(x[k])]
    peers=[x[k] for k in GROUP.get(j,[]) if np.isfinite(x[k])]
    m=p.market[:,45,3]
    aux=[np.median(w) if w else np.nan for w in (others,peers)]
    aux.extend((np.log(p.close[i,j,1]/y[j]),np.log(p.market[i,1,3]/m[i-1]),
                np.log1p(np.sum(p.close[i,j,:2]*p.volume[i,j,:2]))))
    return (x[j],np.log(m[i-1]/m[i-2]),src.shock[i,j],src.scale[i,j],
            *(v if np.isfinite(v) else 0. for v in aux),*(float(not np.isfinite(v)) for v in aux))


def prepare(p):
    src=source(p)
    b=mixed(p,install(p,src,{'T':2}),Scenario(),[('T',)])['T']
    rows={0:[],1:[]}
    for r in b:
        i,j=p.first+int(r['day']),int(r['j'])
        x=known(p,i,j,src)
        for lag in rows:
            rows[lag].append(opportunity(p,r,x,features(p,i,j,lag)))
    return b,rows


def detail(p,b,arr,cfg):
    extra={}
    y=b['T']
    i,j=y['day']+p.first,y['j']
    year=p.days.year.to_numpy()
    for k,x in b.items():
        assert np.array_equal(i,x['day']+p.first) and np.array_equal(j,x['j'])
        v=extra[k]=dict(daily=sums(arr[k]['net'],p.split))
        bought=x['q']>0
        parts=(x['day']<p.split,x['day']>=p.split)
        def totals(values):
            return [values[g].sum() for g in parts]
        year_cross=year[x['day']-1]!=year[x['day']]
        half_cross=x['day']==p.split
        v.update(year_cross=[z.sum() for z in (year_cross,year_cross&bought)],
                 half_cross=[z.sum() for z in (half_cross,half_cross&bought)])
        before=np.where(bought,x['q']*(x['o']-p.close[i-1,j,45]),0.)
        v['before']=totals(before)
        if k not in 'ABCLMN':
            continue
        lag=int(k in 'LMN')
        band=p.band[lag][i,j]
        src=p.fx[lag][0][i]
        assigned=np.isin(band,BANDS[2:])
        assert np.array_equal(x[~assigned],y[~assigned])
        active=assigned&((y['q']>0)|bought)
        both=(y['q']>0)&bought
        changed=active&(~both|(x['sell']!=y['sell'])|(x['buy']!=y['buy']))
        def distinct(mask):
            return [len(np.unique(src[mask&t])) for t in parts]
        v['updates']=distinct((y['q']>0)&assigned)
        v['switches']=distinct(changed)
        v['bands']={}
        for name in BANDS:
            z=band==name
            v['bands'][name]=dict(n=totals(z),eligible=totals(z&(y['q']>0)),net=np.array(totals(z*y['net']))/100,
                      own=np.array(totals(z*x['net']))/100,filled=totals(z&bought),changed=totals(z&changed))
        v['valid_count']=totals(assigned&bought)
        v['own_available']=np.array(totals(assigned*x['net']))/100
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
        t=v['vs_'+d]=(changes if a in 'CN' else compare)(p,b[a],b[d],cfg)
        t['daily']=sums(arr[a]['net']-arr[d]['net'],p.split)
        if d=='T':
            v['comparison']=t['scaled']
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    delayed=s['base']['extra'][dict(A='L',B='M',C='N')[k]]
    return dict(conditional=t['screen_ok'],goals=all(s['base']['tests'][k]['goals']),
                broad=min(t['comparison'])>0,shifted=min(delayed['vs_T']['daily'])>0,
                alternative=k=='A' or min(t['vs_V' if k=='C' else 'vs_U']['daily'])>0,
                own=min(t['own_available'])>0,
                tails=all(min(s[h]['extra'][k][col])>0 for h in MAIN
                          for col in ('minus3','minus3delta','cut','delta_cut')),
                quote=k!='B' or min(t['vs_T']['quote'])>0,
                term=k!='C' or min(t['vs_T']['term'])>0)


def power(k,s):
    t=s['extra'][k]
    return (coverage(s,k+'T') and min(t['paired'])>=20 and
            min(t['updates'])>=20 and min(t['switches'])>=10)

"""Only external counts affect eligibility. All issuers share the notice."""
import numpy as np
from book import Scenario
from series07.orders import coverage
from series07.rules333 import changes
from .rules418 import sums,removed
from .registry import MAIN
from .reshuffle import obtain,choices,prepare,BANDS,source,match,seasonal

BOOKS='ABCTUVWLMNPQRHJKXYZF'
GROUPS=[tuple(BOOKS)]
MATCH=False
SHIFT_X=True
PAIRS=[(k,'T',0.) for k in 'ABC']
CONTRASTS=tuple(('AT BT CT LT MT NT AU BV CW AP BQ CR AH BJ CK AX BY CZ UT VT WT PT QT RT HT JT KT XT YT ZT FT').split())
MORE=(('CT','term'),*((k+'T',f) for k in 'ABC' for f in ('risk','empty_gap','cleaned_gap','season_gap')))
EXCLUDE=['issue'+str(h) for h in range(1,29)]+['stock'+str(h) for h in range(17)]


def rules(p):
    return choices(p,source(p),BOOKS)


def omissions(p,x):
    codes=p.reg[0][p.first+x['day'],4]
    def pair(values):
        return np.array([values[x['day']<p.split].sum(),values[x['day']>=p.split].sum()],dtype=np.int64)
    def contribute(mask):
        z=pair(mask*x['net'])
        overnight=(x['day']==p.split-1)&mask
        crossed=x['next_net'][overnight].sum()
        return z+np.array([-crossed,crossed])
    all_net=contribute(np.ones(len(x),bool))
    return {f:all_net-contribute(codes==int(f[5:]) if f.startswith('issue') else x['j']==int(f[5:]))
            for f in EXCLUDE}


def split_means(p,v,slot,ref,t):
    names=p.band[0][p.first:]
    active=match(names,slot)
    other=[names=='empty',names=='cleaned',(names=='unknown')&np.array(list(map(seasonal,p.days)))]
    delta=np.zeros(len(p.days),np.int64)
    delta[t['day']]=ref['net']-t['net']
    v['calendar']={}
    for name,mask in zip(('own','empty_gap','cleaned_gap','season_gap'),[active,*other]):
        n=[g.sum() for g in np.split(mask,[p.split])]
        net=sums(mask*delta,p.split)
        v['calendar'][name]=dict(n=n,money=net)
        if name=='own':
            base=n,net
        else:
            v[name]=[a/n1-b/n2 if n1 and n2 else None for n1,n2,a,b in zip(base[0],n,base[1],net)]


def detail(p,b,arr,cfg):
    extra={}
    t=b['T']
    i=t['day']+p.first
    masks=t['day']<p.split,t['day']>=p.split
    def totals(data):
        return np.array([data[a].sum() for a in masks])
    def day_count(mask):
        return [len(np.unique(i[m&mask])) for m in masks]
    for k,x in b.items():
        v=extra[k]=dict(daily=sums(arr[k]['net'],p.split))
        assert np.array_equal(x['day'],t['day']) and np.array_equal(x['j'],t['j'])
        bought=x['q']>0
        v.update(early=totals(x['early_due']>=51),missed=totals(x['early_miss']),
                 actual=totals(bought&(x['sell']<54)))
        if k not in 'ABCLMN':
            continue
        lag=int(k in 'LMN')
        band=p.band[lag][i]
        slot=('ABC','LMN')[lag].index(k)
        stamp=p.reg[lag][i,0]
        waiting=stamp>0
        use=match(band,slot)
        assert np.array_equal(x[~use],t[~use])
        changed=(bought!=(t['q']>0))|(bought&(x['sell']!=t['sell']))
        def issues(mask):
            return [len(np.unique(stamp[m&mask&waiting])) for m in masks]
        v['updates']=issues(t['q']>0)
        v['switches']=issues(changed)
        v['eligible_issues']=issues(use)
        v['asof']=issues(use&(t['q']>0))
        v['eligible_days']=day_count(use)
        v['change_days']=day_count(changed)
        v['calls']=totals(use)
        v['bands']={}
        for name in BANDS:
            z=band==name
            v['bands'][name]=dict(n=totals(z),eligible=totals(z&(t['q']>0)),net=totals(z*t['net'])/100,
                      own=totals(z*x['net'])/100,filled=totals(z&bought),changed=totals(z&changed))
        if k not in 'ABC':
            continue
        v['valid_count']=totals(bought&waiting)
        v['own_available']=totals(x['net']*waiting)/100
        v['risk']=totals(use*(x['net'].clip(max=0)-t['net'].clip(max=0)))/100
        split_means(p,v,slot,b['UVW'[slot]],t)
        if cfg==Scenario():
            own,ctrl=omissions(p,x),omissions(p,t)
            v['omit']={key:own[key]/100 for key in EXCLUDE}
            v['omit_delta']={key:(own[key]-ctrl[key])/100 for key in EXCLUDE}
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
    for k,d in CONTRASTS:
        v=extra[k]
        v['vs_'+d]=changes(p,b[k],b[d],cfg)
        v['vs_'+d]['daily']=sums(arr[k]['net']-arr[d]['net'],p.split)
        if d=='T':
            v['comparison']=v['vs_T']['scaled']
    return extra


def power(k,s):
    t=s['extra'][k]
    return (coverage(s,k+'T') and min(t['paired'])>=20 and
            min(t['updates'])>=20 and min(t['switches'])>=10)


def checks(k,s):
    e=s['base']['extra']
    t=e[k]
    pos='ABC'.index(k)
    return dict(conditional=t['screen_ok'],goals=all(s['base']['tests'][k]['goals']),
                broad=min(t['comparison'])>0,shifted=min(e['LMN'[pos]]['vs_T']['daily'])>0,
                alternative=all(min(t['vs_'+u[pos]]['daily'])>0 for u in ('UVW','PQR','HJK','XYZ')),
                own=min(t['own_available'])>0,risk=min(t['risk'])>0,
                term=k!='C' or min(t['vs_T']['term'])>0,
                timing=all(v is not None and v>0 for a,b in MORE if a[0]==k and b.endswith('_gap') for v in t[b]),
                omissions=all(min(v)>0 for col in ('omit','omit_delta') for v in t[col].values()),
                equal_time=all(v is not None and v>0 for v in t['exposure']),
                tails=all(min(s[h]['extra'][k][col])>0 for h in MAIN
                          for col in ('minus3','minus3delta','cut','delta_cut')))

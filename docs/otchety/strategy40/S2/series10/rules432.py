"""One evening assignment, paired morning response and recovery controls."""
import numpy as np
from series07.orders import coverage
from series07.across import ordered,compare,crosses
from series04.rules180 import scale,normalized
from .rules418 import sums,removed
from .registry import MAIN
from .rules431 import source,BANDS,gap
from .dawn_order import obtain,choices,prepare,matched

BOOKS='ABCTUVWLMNPQRHFKJGIE'
GROUPS=[tuple(BOOKS)]
MATCH=False
SHIFT_X=True
PAIRS=[(k,'T',0.) for k in 'ABC']
CONTRASTS=tuple(('AT BT CT LT MT NT AU BV CW AP BQ CR UT VT WT PT QT RT HT FT KT AH BH CH CK KH UF VF WF '
                 'JT GT IT ET CJ CG CI CE').split())
MORE=tuple((a,'quote') for a in 'AT BT CT HT FT KT AH BH CH CK KH JT GT IT ET CJ CG CI CE'.split())+tuple(
    (k+'T',f) for k in 'ABC' for f in ('split_net','risk','gap_loss','gap_diff','match_wait','match_t'))


def rules(p):
    return choices(p,source(p),BOOKS)


def detail(p,b,arr,cfg):
    extra={}
    b={k:ordered(u) for k,u in b.items()}
    y=b['T']
    oldgap=gap(p,y)
    for k,x in b.items():
        v=extra[k]=dict(daily=sums(arr[k]['net'],p.split))
        bought=x['q']>0
        t=x['trigger_day']
        assert np.array_equal(t,y['trigger_day']) and np.array_equal(x['j'],y['j'])
        parts=(t<p.split,t>=p.split)
        shifted=x['day']>t
        assert np.array_equal(shifted,x['buy']<10)
        assert np.isin(x['day']-t,[0,1]).all()
        assert not np.any(x['next_net'][shifted]) and not np.any(x['future_net'][shifted])
        v.update(crosses(p,x,y))
        def total(values):
            return np.array([values[t].sum() for t in parts])
        i,j=t+p.first,x['j']
        v.update(planned=total(x['early_due']>=51),missed=total(x['early_miss']),
                 delayed=total(shifted),next_filled=total(shifted&bought),
                 after_refusal=total(shifted&bought&(y['q']==0)))
        if k not in 'ABCLMN':
            continue
        lag=int(k in 'LMN')
        band=p.band[lag][i]
        assigned=np.isin(band,BANDS[1:3])
        assert np.array_equal(x[~assigned],y[~assigned])
        active=assigned&(y['q']>0)
        both=(y['q']>0)&bought
        changed=assigned&(bought|(y['q']>0))&(~both|(x['sell']!=y['sell'])|(x['buy']!=y['buy']))
        def distinct(mask):
            return [len(np.unique(i[mask&t])) for t in parts]
        v['updates']=distinct(active)
        v['switches']=distinct(changed)
        v['ordinary']=distinct((band=='weekday')&(y['q']>0))
        v['bands']={}
        for name in BANDS:
            z=band==name
            v['bands'][name]=dict(n=total(z),eligible=total(z&(y['q']>0)),net=total(z*y['net'])/100,
                      own=total(z*x['net'])/100,filled=total(z&bought),changed=total(z&changed))
        if k not in 'ABC':
            continue
        v['valid_count']=total(bought&assigned)
        v['held_dates']=distinct(assigned&bought)
        v['event_days']=[np.isin(a,BANDS[1:3]).sum() for a in np.split(p.band[0][p.first:],[p.split])]
        v['reached']=distinct(assigned)
        crossgap=gap(p,x)
        v['gap_diff']=total(assigned*(crossgap-oldgap))/100
        v['gap_loss']=total(assigned*(crossgap.clip(max=0)-oldgap.clip(max=0)))/100
        v['original_gap']=total(assigned*oldgap)/100
        v['original_down']=total(assigned*oldgap.clip(max=0))/100
        if k=='C':
            assert np.array_equal(x[assigned&bought],b['K'][assigned&bought])
        for h,key in enumerate('HJGIE',2):
            subset=assigned&(x['buy']==h+cfg.delay)&(x['status']!='filter')
            assert np.array_equal(x[subset],b[key][subset])
        v['fallback']=total(assigned&(x['status']=='filter'))
        v['other_miss']=total(assigned&~bought&(x['status']!='filter'))
        v['stale']=total(assigned&((p.calendar[i+1]-p.calendar[i]).days.to_numpy()>7))
        v['own_available']=total(x['net']*assigned)/100
        v['risk']=total(assigned*(x['net'].clip(max=0)-y['net'].clip(max=0)))/100
        pre=assigned&bought&~shifted&(x['sell']<54)
        v['before_count']=total(pre)
        v['before']=total(pre*x['net'])/100
        ref=b[dict(A='U',B='V',C='W')[k]]
        v.update(matched(p,x,ref,y,b['F']))
        v['week']={}
        for name,which in [('ends',BANDS[1:3]),('weekday',('weekday',))]:
            rates=[np.isin(g,which).sum() for g in np.split(p.band[0][p.first:],[p.split])]
            money=total(np.isin(band,which)*(ref['net']-y['net']))/100
            v['week'][name]=dict(days=rates,amount=money)
        f,g=v['week'].values()
        v['split_count']=[min(r,s) for r,s in zip(f['days'],g['days'])]
        v['split_net']=[a/max(1,r)-b0/max(1,s) for a,b0,r,s in zip(f['amount'],g['amount'],f['days'],g['days'])]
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
        t=v['vs_'+d]=compare(p,b[a],b[d],cfg)
        t['daily']=sums(arr[a]['net']-arr[d]['net'],p.split)
        t['scaled']=normalized(scale(p,b[a]),scale(p,b[d]))
        if d=='T':
            v['comparison']=t['scaled']
    return extra




def power(k,s):
    t=s['extra'][k]
    paired=t['vs_T']['paired']
    return (coverage(s,k+'T') and min(paired)>=20 and min(t['ordinary'])>=20 and
            min(t['updates'])>=20 and min(t['switches'])>=10 and
            min(t['held_dates'])>=10 and min(t['match_n'])>=10 and min(t['match_distinct'])>=10)


def checks(k,s):
    t=s['base']['extra'][k]
    delayed=s['base']['extra'][dict(A='L',B='M',C='N')[k]]
    return dict(conditional=t['screen_ok'],goals=all(s['base']['tests'][k]['goals']),
                broad=min(t['comparison'])>0,shifted=min(delayed['vs_T']['daily'])>0,
                alternative=all(min(t['vs_'+u]['daily'])>0 for u in dict(A='UP',B='VQ',C='WR')[k]),
                own=min(t['own_available'])>0,weekday=min(t['split_net'])>0,
                risk=min(t['risk'])>0,night=min(t['gap_loss'])>0,
                wait=min(t['vs_H']['daily'])>0,
                recovery=k!='C' or all(min(t['vs_'+h]['daily'])>0 for h in 'KJGIE'),
                timing=min(t['vs_T']['quote'])>0,
                matched=min(t['match_wait']+t['match_t'])>0,
                equal_time=all(v is not None and v>0 for v in t['exposure']),
                tails=all(min(s[h]['extra'][k][col])>0 for h in MAIN
                          for col in ('minus3','minus3delta','cut','delta_cut')))

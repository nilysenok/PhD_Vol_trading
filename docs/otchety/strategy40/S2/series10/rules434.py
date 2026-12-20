"""Compare a continued position with an immediate sale, an earlier application and the short queue."""
import numpy as np
from book import Scenario
from series07.orders import coverage
from series07.rules333 import changes
from .renewal import BOOKS,GROUPS,BANDS,phase,setup,trade,prepare,obtain
from .rules418 import sums,removed
from .registry import MAIN
from .rules433 import EXCLUDE
from .omitted434 import summarize

MATCH=False
SHIFT_X=True
PAIRS=[(k,'T',0.) for k in 'ABC']
CONTRASTS=tuple('AT BT CT LT MT NT AP BQ CR AH BJ CK AV BW CZ AU BU CU AX BX CX UT XT PT QT RT HT JT KT VT WT ZT UX'.split())
MORE=tuple((k+'T',f) for k in 'ABC' for f in ('term','carry','risk','cross'))


def rules(p):
    return setup(p,BOOKS)


def omissions(p,x):
    codes=p.reg[0][p.first+x['day']+4,4]
    morning=x['day'][:,None]+np.arange(1,11)
    right=(x['future_net']*(morning>=p.split)).sum(1)
    left=(x['day']<p.split)*(x['net']-right)
    paid=np.column_stack([left,x['net']-left])
    assert np.array_equal(x['net'],paid.sum(1))
    return {f:paid[codes!=int(f[5:]) if f.startswith('issue') else x['j']!=int(f[5:])].sum(0)
            for f in EXCLUDE}


def detail(p,b,arr,cfg):
    extra={}
    t=b['T']
    i=t['day']+p.first
    masks=t['day']<p.split,t['day']>=p.split
    def totals(data):
        return np.array([data[a].sum() for a in masks])
    eligible=(t['q']>0)&(t['nday']<0)
    late4=b['U']['sell']>224
    late8=t['sell']>440
    calendar=p.calendar
    day=np.array([v.toordinal() for v in calendar.date])
    def interest(x):
        return np.array([p.rf[d+1:d+1+int(h)//54].sum()*a/100 if a else 0.
                         for d,h,a in zip(x['day'],x['sell'],x['debit'])])
    for k,x in b.items():
        v=extra[k]=dict(daily=sums(arr[k]['net'],p.split))
        if k=='X':
            continue
        for field in ('day','j','buy','q','o','guard','posted','debit','release','nday'):
            assert np.array_equal(x[field],t[field])
        if k=='T':
            v['lost']=summarize(p,t,b['X'])
            v['renewals']=totals(eligible)
            v['next_year']=totals(eligible&(calendar.year[i]!=calendar.year[i+4]))
            v['next_half']=totals(eligible&(t['day']<p.split)&(t['day']+4>=p.split))
            v['delays']=[totals(eligible&(late4==a)&(late8==c)) for a in (False,True) for c in (False,True)]
        if k not in 'ABCLMN':
            continue
        lag=int(k in 'LMN')
        band=np.array([('refused' if not r['q'] else 'N' if r['nday']>=0 else phase(p,d,lag))
                       for d,r in zip(i,x)])
        change=x['sell']!=t['sell']
        use=np.isin(band,['known','fresh'])
        assert not (change&~use).any()
        def counts(mask):
            return [len(set(x['at_renewal'][a&mask])-{0}) for a in masks]
        v['updates']=counts(eligible)
        v['switches']=counts(change)
        v['eligible_issues']=counts(use)
        v['change_days']=totals(change)
        v['by_issue']={}
        for number in np.unique(x['at_renewal'][use]):
            rows=x['at_renewal']==number
            v['by_issue'][str(number)]=dict(n=totals(rows&use),changes=totals(rows&change),
                    delta=totals(rows*(x['net']-t['net']))/100,
                    absdelta=totals(rows*abs(x['net']-t['net']))/100)
        v['delayed_sale']=totals(use&(x['sell']>x['due']))
        if k in 'CN':
            v['recovery']={}
            condition=np.full(len(x),'',dtype='U20')
            for pos in np.flatnonzero(use):
                row=x[pos]
                d,j=i[pos],row['j']
                e=row['effective_date']
                mornings=[p.close[h,j,1] for h in range(d+5,d+8) if day[h]>=e]
                if row['sell']<440:
                    tag='early'
                elif day[d+8]<e:
                    tag='after_limit'
                elif not mornings:
                    tag='at_limit'
                elif not np.isfinite(mornings).all():
                    tag='missing_c1'
                else:
                    tag='not_recovered'
                condition[pos]=tag
            for tag in ('early','after_limit','at_limit','missing_c1','not_recovered'):
                v['recovery'][tag]=totals(condition==tag)
            assert np.array_equal(sum(v['recovery'].values()),totals(use))
        v['bands']={}
        for name in BANDS:
            z=band==name
            v['bands'][name]=dict(n=totals(z),eligible=totals(z&eligible),net=totals(z*t['net'])/100,
                      own=totals(z*x['net'])/100,filled=totals(z&(x['q']>0)),changed=totals(z&change))
        if k not in 'ABC':
            continue
        v['valid_count']=totals(use)
        v['own_available']=totals(x['net']*use)/100
        v['risk']=totals(use*(x['net'].clip(max=0)-t['net'].clip(max=0)))/100
        crossed=use&(day[i+8]>=x['effective_date'])
        v['crossed']=totals(crossed)
        v['cross']=[a/100 if n else None for a,n in zip(totals(crossed*(x['net']-t['net'])),v['crossed'])]
        v['avoided']=totals(crossed&(day[i+x['sell']//54]<x['effective_date']))
        v['carry']=totals((x['net']-t['net'])/100-interest(x)+interest(t))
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
    return (coverage(s,k+'TUX') and min(t['paired'])>=20 and
            min(t['updates'])>=20 and min(t['switches'])>=10)


def checks(k,s):
    e=s['base']['extra']
    t=e[k]
    pos='ABC'.index(k)
    return dict(conditional=t['screen_ok'],goals=all(s['base']['tests'][k]['goals']),
                broad=min(t['comparison'])>0,shifted=min(e['LMN'[pos]]['vs_T']['daily'])>0,
                alternative=all(min(t['vs_'+u[pos]]['daily'])>0 for u in ('PQR','HJK','VWZ','UUU','XXX')),
                own=min(t['own_available'])>0,risk=min(t['risk'])>0,
                term=min(t['vs_T']['term'])>0,carry=min(t['carry'])>0,
                crossing=all(v is not None and v>0 for v in t['cross']),
                omissions=all(min(v)>0 for col in ('omit','omit_delta') for v in t[col].values()),
                equal_time=all(v is not None and v>0 for v in t['exposure']),
                tails=all(min(s[h]['extra'][k][col])>0 for h in MAIN
                          for col in ('minus3','minus3delta','cut','delta_cut')))

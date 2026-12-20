"""Cross-group decline. Preserve a date quota before all execution constraints."""
import numpy as np
from k12dev import NAMES
from rules68 import SECTORS
from book import Scenario
from series07.orders import install,compare
from series07.at_open import mixed
from .rules420 import source,BOOKS,MATCH,GROUPS,PAIRS,CONTRASTS,power
from .fx import features,obtain
from .screen import opportunity
from .registry import MAIN
from .rules418 import removed,sums

BANDS=('ordinary','no_update','no_beta','positive','zero','negative')
SHIFT_X=True
MORE=()
GROUP_IDS=[[NAMES.index(key) for key in group.split()] for group in SECTORS]


def breadth(a,b):
    if not np.isfinite(a+b).all():
        return (-1.,)*5,False
    falling=b<a
    f=tuple(falling[idx].mean() for idx in GROUP_IDS)
    return (*f,falling.mean()),sum(x>.5 for x in f)>=3 and falling.sum()>=9


def priority(p,src):
    p.band={lag:np.full(src.signal.shape,'',dtype='U10') for lag in (0,1)}
    allow={k:src.signal.copy() for k in BOOKS}
    p.regressors={}
    for i in np.flatnonzero(src.signal.any(1)):
        H=np.flatnonzero(src.signal[i])
        width,broad=breadth(p.close[i-2,:,45],p.close[i-1,:,45])
        broad=broad and len(H)>1
        z={j:round(float(src.shock[i,j]),10) for j in H}
        n=(len(H)+1)//2 if broad else len(H)
        best=sorted(H,key=lambda j:(z[j],j))[:n]
        weak=sorted(H,key=lambda j:(-z[j],j))[:n]
        allow['T'][i,H]=np.isin(H,best)
        allow['V'][i,H]=np.isin(H,weak)
        m=np.log(p.market[i-1,45,3]/p.market[i-2,45,3])
        for lag,(a,b,c) in enumerate(('ABC','LMN')):
            vals={j:features(p,i,j,lag) for j in H}
            absent=('ordinary' if not broad else 'no_update' if not p.fx[lag][0][i] else
                    'no_beta' if not all(v[0] for v in vals.values()) else None)
            g={j:round(float(v[3]),10) for j,v in vals.items()}
            top=sorted(H,key=lambda j:(-g[j],z[j],j))[:n]
            for j in H:
                chosen=j in best
                p.band[lag][i,j]=absent or ('positive' if g[j]>0 else 'negative' if g[j]<0 else 'zero')
                allow[a][i,j]=chosen and (bool(absent) or g[j]>=0)
                allow[b][i,j]=chosen if absent else g[j]>0
                allow[c][i,j]=chosen if absent else j in top
                gap=np.log(p.close[i,j,1]/p.close[i-1,j,45])
                missing=not np.isfinite(gap)
                x=(src.shock[i,j],src.scale[i,j],m,0. if missing else gap,missing,*width,len(H),chosen,*vals[j])
                u=(0.,)*4 if absent else (1.,sum(v<0 for v in g.values())/len(H),
                                sum(g.values())/len(H),sum(v>g[j] for v in g.values())/len(H))
                p.regressors[i,j,lag]=tuple(map(float,x)),u
            assert allow[c][i,H].sum()==n and np.all(allow[a][i,H]<=allow['T'][i,H])
    return allow


def rules(p):
    src=source(p)
    return install(p,src,dict.fromkeys(BOOKS,2),priority(p,src))


def prepare(p):
    src=source(p)
    allow=priority(p,src)
    b=mixed(p,install(p,src,{'T':2},allow),Scenario(),[('T',)])['T']
    rows={0:[],1:[]}
    for r in b:
        i,j=p.first+int(r['day']),int(r['j'])
        for lag in rows:
            rows[lag].append(opportunity(p,r,*p.regressors[i,j,lag]))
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
        neg=(-arr[k]['net']).clip(min=0)
        v['simultaneous']=sums(neg*((neg>0).sum(axis=1)>=2)[:,None],p.split)
        v['capital_time']=[z.sum() for z in np.split(arr[k]['exp'],[p.split])]
        v['entry_count']=totals(bought)
        v['entry_net']=np.array(totals(x['net']))/100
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
        assigned=np.isin(band,BANDS[3:])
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
        t=v['vs_'+d]=compare(p,b[a],b[d],cfg)
        t['daily']=sums(arr[a]['net']-arr[d]['net'],p.split)
        if d=='T':
            v['comparison']=t['scaled']
    return extra

def checks(k,s):
    e=s['base']['extra']
    t=e[k]
    delayed=e[dict(A='L',B='M',C='N')[k]]
    def per(key,count,value,i):
        return e[key][value][i]/e[key][count][i] if e[key][count][i]>0 else np.nan
    return dict(conditional=t['screen_ok'],goals=all(s['base']['tests'][k]['goals']),
                broad=min(t['comparison'])>0,shifted=min(delayed['vs_T']['daily'])>0,
                alternative=k=='A' or min(t['vs_V' if k=='C' else 'vs_U']['daily'])>0,
                own=min(t['own_available'])>0,
                equal_time=all(v is not None and v>0 for v in t['exposure']),
                per_entry=all(per(k,'entry_count','entry_net',i)>=per('T','entry_count','entry_net',i)
                              for i in (0,1)),
                common_risk=all(per(k,'capital_time','simultaneous',i)<per('T','capital_time','simultaneous',i)
                                for i in (0,1)),
                tails=all(min(s[h]['extra'][k][col])>0 for h in MAIN
                          for col in ('minus3','minus3delta','cut','delta_cut')))

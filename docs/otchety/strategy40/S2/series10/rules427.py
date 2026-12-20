"""Shared signs on a frozen set of simultaneous evening rights."""
import numpy as np
from book import Scenario
from series07.at_open import mixed
from series07.orders import install,compare
from series07.rules333 import changes
from .rules420 import source,power,PAIRS
from .rules421 import breadth
from .rules418 import sums,removed
from .registry import MAIN
from .screen import opportunity
from .metal import fields,obtain

BOOKS='ABCTUXYLMNPQRIJK'
GROUPS=[tuple(BOOKS)]
MATCH=False
SHIFT_X=True
CONTRASTS=tuple('AT BT CT LY MY NY AX BX CX AU BU CU AP BQ CR AI BJ CK'.split())
MORE=(('CT','term'),*((k+'T','split_net') for k in 'ABC'))
BANDS=('alone','no_update','no_fit','joint','mixed','other')
SINGLE=dict(A='PI',B='QJ',C='RK')


def score(p,i,H,lag):
    obs={j:fields(p,i,j,lag) for j in H}
    def values(a,z,_):
        e=a[1]*a[5]
        return tuple(round(float(t),10) for t in (e,z[-1],e+z[-1]))
    grades={j:values(*obs[j]) for j in H}
    n=len(H)
    label='alone' if n<2 else 'no_update' if not p.metal[lag][0][i] else (
        None if all(v[0][-1] for v in obs.values()) else 'no_fit')
    shares=(0.,)*4
    if not label:
        def share(fn):
            return sum(fn(e,g) for e,g,_ in grades.values())/n
        shares=(share(lambda e,g:e<0),share(lambda e,g:g<0),share(lambda e,g:e<0 and g<0),
                share(lambda e,g:e*g<0))
        label='joint' if shares[2]>.5 else 'mixed' if shares[3]>0 else 'other'
    return label,shares,grades,obs


def permits(p,src):
    ok={k:src.signal.copy() for k in BOOKS}
    p.regressors={}
    p.roster={}
    p.band={lag:np.full(src.signal.shape,'',dtype='U10') for lag in (0,1)}
    for i in np.flatnonzero(src.signal.any(1)):
        H=p.roster[i]=tuple(np.flatnonzero(src.signal[i]))
        n=(len(H)+1)//2
        order=sorted(H,key=lambda j:(round(float(src.shock[i,j]),10),j))
        wide,_=breadth(p.close[i-2,:,45],p.close[i-1,:,45])
        m=np.log(p.market[i-1,45,3]/p.market[i-2,45,3])
        def grant(key,ids):
            ok[key][i,list(H)]=np.isin(H,ids)
        grant('U',order[:n])
        for lag,(a,b,c,t) in enumerate(('ABCT','LMNY')):
            label,shares,w,data=score(p,i,H,lag)
            active=label in BANDS[3:]
            def ranked(col):
                return sorted(order,key=lambda j:-w[j][col]) if active else order
            base=ranked(2)
            opposite=sorted(base,key=lambda j:w[j][0]*w[j][1]>=0) if active else base
            grant(t,base[:n])
            grant(c,base[:n])
            grant(a,base[:n] if shares[2]<=.5 else [])
            grant(b,opposite[:n])
            if not lag:
                for h,(first,second,third) in enumerate(('PQR','IJK')):
                    grant(first,base[:n] if shares[h]<=.5 else [])
                    grant(second,ranked(h)[:n])
                    grant(third,base[:n])
            assert ok[b][i].sum()==ok[t][i].sum()==n
            for j in H:
                p.band[lag][i,j]=label
                gap=np.log(p.close[i,j,1]/p.close[i-1,j,45])
                missing=not np.isfinite(gap)
                u,z,_=data[j]
                M=p.metal[lag][5][i].mean() if u[4] else 0.
                x=(src.shock[i,j],src.scale[i,j],m,0. if missing else gap,missing,*wide,len(H),
                   ok[t][i,j],*u,M,u[1]*u[5],z[-1],*shares[:2],active)
                p.regressors[i,j,lag]=(tuple(map(float,x)),shares[2:])
    return ok


def prepare(p):
    r=source(p)
    permits(p,r)
    book=mixed(p,install(p,r,{'X':2}),Scenario(),[('X',)])['X']
    rows={0:[],1:[]}
    for v in book:
        for lag in rows:
            rows[lag].append(opportunity(p,v,*p.regressors[p.first+int(v['day']),int(v['j']),lag]))
    return book,rows


def tomorrow(p,i,lag):
    if (i,lag) not in p.later:
        p.later[i,lag]=score(p,i+1,p.roster[i],lag)[:2]
    return p.later[i,lag]


def execute(p,key,i,j,opening,q,paid,cfg,limit):
    if key not in 'CNRK':
        return limit
    assert q>0 and limit==224
    _,s=tomorrow(p,i,int(key=='N'))
    return 62 if s[dict(R=0,K=1,C=2,N=2)[key]]>.5 else limit


def rules(p):
    r=source(p)
    p.execute=execute
    p.later={}
    return install(p,r,dict.fromkeys(BOOKS,2),permits(p,r))


def loss(v,k,h):
    keys=k+'T'+SINGLE[k]
    capital=[v[j]['capital_time'][h] for j in keys]
    if min(capital)<=0:
        return 0.,0
    values=[v[j]['simultaneous'][h]*min(capital)/t for j,t in zip(keys,capital)]
    return min(values[1:])-values[0],1


def detail(p,b,arr,cfg):
    extra={}
    for k,x in b.items():
        v=extra[k]=dict(daily=sums(arr[k]['net'],p.split))
        bought=x['q']>0
        parts=(x['day']<p.split,x['day']>=p.split)
        def total(values):
            return np.array([values[t].sum() for t in parts])
        i,j=x['day']+p.first,x['j']
        v.update(short=total(bought&(x['due']==62)),waited=total(x['buy']>p.entries['X'][i,j]+cfg.delay))
        neg=(-arr[k]['net']).clip(min=0)
        joint=neg*((neg>0).sum(axis=1)>=2)[:,None]
        v['simultaneous']=sums(joint,p.split)
        v['worst']=[v.sum(axis=1).max()/100 for v in np.split(joint,[p.split])]
        v['capital_time']=[z.sum() for z in np.split(arr[k]['exp'],[p.split])]
        if k not in 'ABCLMN':
            continue
        lag=int(k in 'LMN')
        ref='Y' if lag else 'T'
        y=b[ref]
        band=p.band[lag][i,j]
        late=k in 'CN'
        src=p.metal[lag][0][i+int(late)]
        if late:
            state=np.array([tomorrow(p,u,lag)[0] if q else 'absent'
                            for u,w,q in zip(i,j,x['q'])])
        else:
            state=band
        assigned=np.isin(state,BANDS[3:])
        assert np.array_equal(x[~assigned],y[~assigned])
        active=assigned&(y['q']>0)
        both=(y['q']>0)&bought
        changed=assigned&(bought|(y['q']>0))&(~both|(x['sell']!=y['sell'])|(x['buy']!=y['buy']))
        def distinct(mask):
            return [len(np.unique(src[mask&t])) for t in parts]
        v['updates']=distinct(active)
        v['switches']=distinct(changed)
        v['bands']={}
        for name in BANDS:
            z=band==name
            v['bands'][name]=dict(n=total(z),eligible=total(z&(y['q']>0)),net=total(z*y['net'])/100,
                      own=total(z*x['net'])/100,filled=total(z&bought),changed=total(z&changed))
        if late:
            rate=np.array([tomorrow(p,u,lag)[0]=='no_update' if q else False for u,q in zip(i,x['q'])])
            v['no_next']=total(rate)
        if k not in 'ABC':
            continue
        v['own_available']=total(x['net']*assigned)/100
        v['valid_count']=total(bought&assigned)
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
    for k in 'ABC':
        extra[k]['split_net'],extra[k]['split_count']=map(list,zip(*(loss(extra,k,h) for h in (0,1))))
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
                broad=min(t['comparison'])>0,shifted=min(delayed['vs_Y']['daily'])>0,
                alternative=all(min(t['vs_'+u]['daily'])>0 for u in 'XU'+SINGLE[k]),
                own=min(t['own_available'])>0,relative=min(t['split_net'])>0,
                term=k!='C' or min(t['vs_T']['term'])>0,
                equal_time=all(v is not None and v>0 for v in t['exposure']),
                tails=all(min(s[h]['extra'][k][col])>0 for h in MAIN
                          for col in ('minus3','minus3delta','cut','delta_cut')))

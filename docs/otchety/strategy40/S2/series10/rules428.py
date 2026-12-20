"""Dollar and residual signs at fixed sum. All three indicators are functions of X."""
import numpy as np
from book import Scenario
from series07.orders import install,coverage,compare
from series07.at_open import mixed
from series07.rules333 import changes
from .rules418 import sums,removed
from .rules424 import source,prior
from .rules420 import PAIRS,power
from .registry import MAIN
from .metal import obtain,fields
from .screen import opportunity

BOOKS='ABCTUVWPXYLMN'
GROUPS=[tuple(BOOKS)]
MATCH=False
SHIFT_X=True
CONTRASTS=tuple('AT BT CT LY MY NY AX BX CX AU BU CU AW BP CV'.split())
MORE=(('CT','term'),*((k+'T','split_net') for k in 'ABC'))
BANDS=('no_update','no_fit','ordinary','both','harm','help','neutral')
UNIT=10**10
C=14_000_000


def units(v):
    return int(round(round(float(v),10)*UNIT))


def flags(f,m,e,g):
    small=min(abs(f),abs(m))
    if f*m>=0 or small<C or abs(f+m)>small:
        return 'ordinary',(0.,0.,0.)
    loss,support=(e,g) if f<0 else (g,e)
    a=loss<=-C
    b=support>=C
    return ('both' if a and b else 'harm' if a else 'help' if b else 'neutral'),(1.,float(a),float(b))


def current(p,i,j,lag):
    a,z,label=fields(p,i,j,lag)
    f,m,e,g=map(units,(a[1],p.metal[lag][5][i].mean() if a[4] else 0.,a[5]*a[1],z[-1]))
    x=(a[0],f/UNIT,*a[2:-1],m/UNIT,(f+m)/UNIT,(f*m)/(UNIT**2),e/UNIT,g/UNIT,
       (e+g)/UNIT,(e*g)/(UNIT**2),a[-1])
    if a[-1]:
        name,terms=flags(f,m,e,g)
    else:
        name,terms=('no_fit' if a[4] else 'no_update'),(0.,)*3
    return x,terms,name,(f+m,e+g,min(e,g),max(e,g))


def prepare(p):
    r,h=source(p)
    b=mixed(p,install(p,r,{'X':h}),Scenario(),[('X',)])['X']
    out={0:[],1:[]}
    for row in b:
        i,j=p.first+int(row['day']),int(row['j'])
        x=prior(p,i,j,h[i,j],r.shock[i,j],r.scale[i,j])
        for lag in out:
            a,z,_,_=current(p,i,j,lag)
            out[lag].append(opportunity(p,row,(*x,*a),z))
    return b,out


def after(p,i,j,lag):
    if p.band[lag][i,j] not in BANDS[3:]:
        return 'no_start'
    return current(p,i+1,j,lag)[2]


def execute(p,key,i,j,opening,q,paid,cfg,limit):
    if key not in 'CNV':
        return limit
    assert q and limit==224
    status=after(p,i,j,int(key=='N'))
    if status=='ordinary' or (key=='V' and status in BANDS[3:]):
        return 62
    return limit


def choices(p,r,h):
    allow={k:r.signal.copy() for k in BOOKS}
    p.band={lag:np.full(r.signal.shape,'',dtype='U10') for lag in (0,1)}
    for i,j in zip(*np.where(r.signal)):
        shock=units(r.shock[i,j])
        for lag,(a,b,c,t) in enumerate(('ABCT','LMNY')):
            x,d,label,(rub,load,low,high)=current(p,i,j,lag)
            p.band[lag][i,j]=label
            if not x[-1]:
                continue
            ok=shock<load
            allow[t][i,j]=allow[c][i,j]=ok
            allow[a][i,j]=ok and not d[1]
            allow[b][i,j]=ok and bool(d[2])
            if not lag:
                allow['U'][i,j]=shock<rub
                allow['V'][i,j]=ok
                allow['W'][i,j]=ok and (not d[0] or low>-C)
                allow['P'][i,j]=ok and d[0] and high>=C
    p.execute=execute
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
        v.update(short=total(bought&(x['due']==62)),waited=total(x['buy']>p.entries['X'][i,j]+cfg.delay))
        if k not in 'ABCLMN':
            continue
        lag=int(k in 'LMN')
        ref='Y' if lag else 'T'
        y=b[ref]
        band=p.band[lag][i,j]
        late=k in 'CN'
        src=p.metal[lag][0][i+int(late)]
        if late:
            state=np.array([after(p,u,w,lag) if q else 'absent'
                            for u,w,q in zip(i,j,x['q'])])
        else:
            state=band
        assigned=np.isin(state,BANDS[2:])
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
            v['next_absent']=total(np.isin(state,BANDS[:2])&bought)
            v['persisted']=total(np.isin(state,BANDS[3:])&bought)
        if k not in 'ABC':
            continue
        met=np.isin(band,BANDS[3:])
        v['valid_count']=total(assigned&bought)
        v['own_available']=total(assigned*x['net'])/100
        v['split_count']=total(met&bought)
        v['split_net']=total(met*x['net'])/100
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
                broad=min(t['comparison'])>0,shifted=min(delayed['vs_Y']['daily'])>0,
                alternative=all(min(t['vs_'+u]['daily'])>0 for u in dict(A='XUW',B='XUP',C='XUV')[k]),
                own=min(t['own_available'])>0,relative=min(t['split_net'])>0,
                nonredundant=False,term=k!='C' or min(t['vs_T']['term'])>0,
                equal_time=all(v is not None and v>0 for v in t['exposure']),
                tails=all(min(s[h]['extra'][k][col])>0 for h in MAIN
                          for col in ('minus3','minus3delta','cut','delta_cut')))

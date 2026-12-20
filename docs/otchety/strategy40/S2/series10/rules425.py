"""Freeze one historical substitute and separate a forecast, an order and a subsequent maturity."""
import math
import numpy as np
from book import Scenario
from series07.orders import install,coverage,compare
from series07.at_open import mixed
from series07.rules333 import changes
from .rules418 import sums,removed
from .rules424 import BOOKS,GROUPS,PAIRS,rounded,source,prior
from .registry import MAIN
from .metal import obtain,fields
from .screen import opportunity

BANDS=('unpaired','no_update','no_fit','down','zero','up')
SHIFT_X=True
CONTRASTS=tuple('AT BT CT LY MY NY AX BX CX AU BU CU BW CV TX'.split())
MORE=(('BT','quote'),('CT','term'),*((k+'T','split_net') for k in 'ABC'))
MATCH=False


def select(p,i,j):
    y=p.close[i-61:i,:,45]
    if len(y)!=61 or not np.isfinite(y[:,j]).all():
        return None
    ids=np.flatnonzero(np.isfinite(y).all(0)&(np.arange(y.shape[1])!=j))
    if not len(ids):
        return None
    diff=np.diff(np.log(y),axis=0)
    z=np.log(y[:,j,None]/y[:,ids])
    def center(v):
        return v-v.mean(axis=0)
    previous=center(z[:-1])
    move=np.diff(z,axis=0)
    cov=(center(diff[:,j,None])*center(diff[:,ids])).mean(axis=0)
    distance=np.sqrt((move**2).mean(axis=0))
    numer=(previous*move).sum(axis=0)
    denom=(previous**2).sum(axis=0)
    candidates=[]
    for a,k in enumerate(ids):
        if denom[a]<=0 or round(float(cov[a]),14)<=0:
            continue
        slope=rounded(numer[a]/denom[a])
        if slope<0:
            candidates.append((rounded(distance[a]),int(k),slope))
    return min(candidates) if candidates else None


def pair(p,i,j,h):
    selected=select(p,i,j)
    if selected is None:
        return None
    distance,k,slope=selected
    if not p.present[i,k,h-3:h].all():
        return None
    return k,math.log(p.close[i,k,h-1]/p.open[i,k,h-3]),slope,distance


def measured(p,i,j,pairing,lag):
    a,z,_=fields(p,i,j,lag)
    if pairing is None:
        return (*a[:-1],*(0.,)*5),0.,0.,'unpaired'
    b,w,_=fields(p,i,pairing[0],lag)
    eligible=bool(a[-1] and b[-1])
    x=(*a[:-1],*b[5:9],float(eligible))
    e=(a[5]-b[5])*a[1] if a[4] and np.isfinite(p.metal[lag][-1][i,[j,pairing[0]],0]).all() else 0.
    if not eligible:
        return x,e,0.,'no_fit' if a[4] else 'no_update'
    g=z[-1]-w[-1]
    return x,e,g,'down' if rounded(g)<0 else 'up' if rounded(g)>0 else 'zero'


def prepare(p):
    r,h=source(p)
    b=mixed(p,install(p,r,{'X':h}),Scenario(),[('X',)])['X']
    out={0:[],1:[]}
    for row in b:
        i,j=p.first+int(row['day']),int(row['j'])
        k=int(h[i,j])
        x=prior(p,i,j,k,r.shock[i,j],r.scale[i,j])
        other=pair(p,i,j,k)
        past=(1.,*other[1:]) if other else (0.,)*4
        for lag in out:
            a,_,g,_=measured(p,i,j,other,lag)
            out[lag].append(opportunity(p,row,(*x,*past,*a),(g,)))
    return b,out


def execute(p,key,i,j,opening,q,paid,cfg,limit):
    if key not in 'CNV':
        return limit
    assert q>0 and limit==224
    _,e,g,band=measured(p,i+1,j,p.matches[i,j],int(key=='N'))
    if band in BANDS[3:] and rounded(e if key=='V' else g)<0:
        return 62
    return limit


def choices(p,r,h):
    p.execute=execute
    allow={k:np.zeros_like(r.signal) for k in BOOKS}
    allow['X']=r.signal.copy()
    slots={k:h.copy() for k in BOOKS}
    p.matches={}
    p.band={lag:np.full(r.signal.shape,'',dtype='U12') for lag in (0,1)}
    for i,j in zip(*np.where(r.signal)):
        start=int(h[i,j])
        other=p.matches[i,j]=pair(p,i,j,start)
        if other is None:
            for states in p.band.values():
                states[i,j]='unpaired'
            continue
        peer=other[0]
        gap=rounded(r.shock[i,j]-other[1])
        allow['U'][i,j]=gap<0
        for lag,(a,b,c,t) in enumerate(('ABCT','LMNY')):
            _,e,g,band=measured(p,i,j,other,lag)
            p.band[lag][i,j]=band
            if gap>=min(0.,rounded(e)):
                continue
            allow[t][i,j]=allow[c][i,j]=True
            allow[a][i,j]=gap<rounded(e+g)
            if not lag:
                allow['V'][i,j]=True
            for key,wait in [(b,band=='down')]+([] if lag else [('W',band in BANDS[3:])]):
                if wait:
                    slots[key][i,j]=start+3
                    present=p.present[i,[j,peer],start:start+3].all()
                    allow[key][i,j]=present and p.close[i,peer,start+2]>=p.close[i,peer,start-1]
                else:
                    allow[key][i,j]=True
    return install(p,r,slots,allow)


def rules(p):
    return choices(p,*source(p))


def relative(p,x,eligible):
    qty=np.zeros((2,2),int)
    money=np.zeros((2,2))
    peers=[set(),set()]
    for row in x[(x['q']>0)&eligible]:
        d,j=int(row['day']),int(row['j'])
        i=d+p.first
        half=int(d>=p.split)
        h,k=divmod(int(row['sell']),54)
        peer=p.matches[i,j][0]
        peers[half].add((i,peer))
        a=p.open[i,peer,row['buy']]
        b=p.open[i+h,peer,k]
        qty[half,0]+=1
        if np.isfinite(a+b):
            qty[half,1]+=1
            money[half]+=[row['net'],row['net']-row['debit']*(b/a-1.)]
    return dict(observed=qty,unique_peers=list(map(len,peers)),valid_count=qty[:,1],
                split_count=qty[:,1],own_available=money[:,0]/100,split_net=money[:,1]/100)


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
            state=np.array([measured(p,u+1,w,p.matches[u,w],lag)[3] if q else 'absent'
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
        if k not in 'ABC':
            continue
        v.update(relative(p,x,assigned))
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
                alternative=all(min(t['vs_'+u]['daily'])>0 for u in dict(A='XU',B='XUW',C='XUV')[k]),
                own=min(t['own_available'])>0,relative=min(t['split_net'])>0,
                quote=k!='B' or min(t['vs_T']['quote'])>0,term=k!='C' or min(t['vs_T']['term'])>0,
                equal_time=all(v is not None and v>0 for v in t['exposure']),
                tails=all(min(s[h]['extra'][k][col])>0 for h in MAIN
                          for col in ('minus3','minus3delta','cut','delta_cut')))


def power(k,s):
    t=s['extra'][k]
    return (coverage(s,k+'T') and min(t['paired'])>=20 and
            min(t['updates'])>=20 and min(t['switches'])>=10 and
            all(n>=20 and n>=.95*count for count,n in t['observed']))
